import json

import pytest

from mini_rl.agent import (
    FinalAnswer,
    InvalidAction,
    ToolCall,
    parse_action,
    rollout_episode,
    rollout_agent_group,
)

from mini_rl.lookup_env import (
    KVStoreEnv,
    LookupSumTask,
    LookupSumVerifier,
)


class ScriptedPolicy:
    """Deterministic policy for testing agent execution."""

    def __init__(self, outputs: list[str]):
        self.outputs = iter(outputs)
        self.histories = []

    def generate(self, messages) -> str:
        self.histories.append(messages)
        return next(self.outputs)


def make_task() -> LookupSumTask:
    return LookupSumTask(
        keys=("apple", "banana"),
        records=(
            ("apple", 17),
            ("banana", 25),
            ("orange", 93),
        ),
    )


def lookup_action(key: str) -> str:
    return json.dumps({
        "type": "tool_call",
        "name": "lookup",
        "arguments": {
            "key": key,
        },
    })


def final_action(answer: int) -> str:
    return json.dumps({
        "type": "final",
        "answer": answer,
    })

def test_parse_action():
    action = parse_action(
        lookup_action("apple")
    )

    assert isinstance(action, ToolCall)

    assert action.name == "lookup"

    assert action.arguments == {
        "key": "apple"
    }

    assert parse_action(
        final_action(42)
    ) == FinalAnswer(42)

    for text in [
        "not json",
        '{"type":"final"}',
        '{"type":"final","answer":true}',
        '{"type":"final","answer":"42"}',
    ]:
        assert isinstance(
            parse_action(text),
            InvalidAction,
        )

def test_environment_independent_of_task():
    # No task object is required.
    env = KVStoreEnv(
        records=(
            ("apple", 17),
            ("banana", 25),
        ),
    )

    with pytest.raises(
        RuntimeError,
        match="Environment is not active",
    ):
        env.execute(
            ToolCall(
                "lookup",
                {"key": "apple"},
            )
        )

    # KVStore does not produce a user prompt.
    assert env.reset() is None

    tools = env.tools()

    assert len(tools) == 1
    assert tools[0].name == "lookup"

    observation = env.execute(
        ToolCall(
            "lookup",
            {"key": "apple"},
        )
    )

    result = json.loads(observation)

    assert result["ok"]
    assert result["value"] == 17

    assert env.successful_lookups == 1

    env.close()

    with pytest.raises(
        RuntimeError,
        match="Environment is not active",
    ):
        env.execute(
            ToolCall(
                "lookup",
                {"key": "apple"},
            )
        )

    # Repeated close is safe.
    env.close()

    # Reset starts a new independent episode.
    env.reset()

    assert env.successful_lookups == 0

    env.close()


def test_recoverable_tool_errors():
    task = make_task()

    env = KVStoreEnv(task.records)

    env.reset()

    cases = [
        (
            ToolCall("unknown_tool", {}),
            "unknown_tool",
        ),
        (
            ToolCall(
                "lookup",
                {"key": "missing"},
            ),
            "unknown_key",
        ),
        (
            ToolCall(
                "lookup",
                {"key": 123},
            ),
            "invalid_arguments",
        ),
        (
            ToolCall("lookup", {}),
            "invalid_arguments",
        ),
        (
            ToolCall(
                "lookup",
                {
                    "key": "apple",
                    "extra": True,
                },
            ),
            "invalid_arguments",
        ),
    ]

    for action, expected_error in cases:
        observation = json.loads(
            env.execute(action)
        )

        assert not observation["ok"]

        assert (
            observation["error"]
            == expected_error
        )

    assert env.successful_lookups == 0

    result = json.loads(
        env.execute(
            ToolCall(
                "lookup",
                {"key": "apple"},
            )
        )
    )

    assert result["value"] == 17

    env.close()


def test_lookup_sum_verifier():
    task = make_task()

    env = KVStoreEnv(task.records)

    verifier = LookupSumVerifier()

    env.reset()

    assert verifier.evaluate(
        task,
        env,
        FinalAnswer(42),
    ) == 1.0

    assert verifier.evaluate(
        task,
        env,
        FinalAnswer(17),
    ) == 0.0

    # No final answer means the task is incomplete.
    assert verifier.evaluate(
        task,
        env,
        None,
    ) == 0.0

    env.close()


def test_successful_multi_turn_trajectory():
    task = make_task()

    policy = ScriptedPolicy([
        lookup_action("apple"),
        lookup_action("banana"),
        final_action(42),
    ])

    env = KVStoreEnv(task.records)

    trajectory = rollout_episode(
        task=task,
        policy=policy,
        env=env,
        verifier=LookupSumVerifier(),
        max_turns=3,
    )

    assert trajectory.reward == 1.0

    assert trajectory.terminated
    assert not trajectory.truncated

    assert trajectory.final_answer == FinalAnswer(42)

    assert len(trajectory.turns) == 3

    assert [
        message.role
        for message in trajectory.messages
    ] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]

    # Task and tool definitions were combined
    # into the initial prompt.
    assert task.instruction in trajectory.prompt
    assert "lookup" in trajectory.prompt

    # The first generation only sees the task prompt.
    assert len(policy.histories[0]) == 1

    # The second generation sees the first tool result.
    assert len(policy.histories[1]) == 3

    first_observation = json.loads(
        policy.histories[1][-1].content
    )

    assert first_observation["value"] == 17

    # The third generation sees both tool results.
    assert len(policy.histories[2]) == 5

    second_observation = json.loads(
        policy.histories[2][-1].content
    )

    assert second_observation["value"] == 25

    assert env.successful_lookups == 2

    # The environment must already be closed.
    with pytest.raises(RuntimeError):
        env.execute(
            ToolCall(
                "lookup",
                {"key": "apple"},
            )
        )


def test_invalid_action_can_recover():
    task = make_task()

    policy = ScriptedPolicy([
        "invalid json",
        lookup_action("apple"),
        lookup_action("banana"),
        final_action(42),
    ])

    env = KVStoreEnv(task.records)

    trajectory = rollout_episode(
        task=task,
        policy=policy,
        env=env,
        verifier=LookupSumVerifier(),
        max_turns=4,
    )

    assert len(trajectory.turns) == 4

    assert isinstance(
        trajectory.turns[0].action,
        InvalidAction,
    )

    observation = json.loads(
        trajectory.turns[0].observation
    )

    assert observation == {
        "ok": False,
        "error": "invalid_json",
    }

    assert trajectory.reward == 1.0

    assert env.successful_lookups == 2


def test_max_turns_truncation():
    task = make_task()

    policy = ScriptedPolicy([
        lookup_action("apple"),
        lookup_action("apple"),
        lookup_action("apple"),
    ])

    trajectory = rollout_episode(
        task=task,
        policy=policy,
        env=KVStoreEnv(task.records),
        verifier=LookupSumVerifier(),
        max_turns=3,
    )

    assert len(trajectory.turns) == 3

    assert trajectory.truncated
    assert not trajectory.terminated

    assert trajectory.final_answer is None

    assert trajectory.reward == 0.0


def test_group_rollout_isolation():
    task = make_task()

    environments = []

    def env_factory():
        env = KVStoreEnv(task.records)
        environments.append(env)
        return env

    policy = ScriptedPolicy([
        # Trajectory 0.
        lookup_action("apple"),
        lookup_action("banana"),
        final_action(42),

        # Trajectory 1.
        lookup_action("apple"),
        final_action(17),
    ])

    group = rollout_agent_group(
        task=task,
        policy=policy,
        env_factory=env_factory,
        verifier=LookupSumVerifier(),
        group_size=2,
    )

    assert group.rewards == [
        1.0,
        0.0,
    ]

    assert len(environments) == 2

    assert (
        environments[0]
        is not environments[1]
    )

    assert (
        environments[0].successful_lookups
        == 2
    )

    assert (
        environments[1].successful_lookups
        == 1
    )

    # The second trajectory must start with
    # a fresh conversation history.
    assert len(policy.histories[3]) == 1

    assert (
        group.trajectories[0].prompt
        == group.trajectories[1].prompt
    )


def test_verification_before_environment_close():
    task = make_task()

    events = []

    class TrackingEnv(KVStoreEnv):
        def reset(self):
            super().reset()

            events.append("reset")

            return "Environment is ready."

        def close(self):
            events.append("close")

            super().close()

    class TrackingVerifier(LookupSumVerifier):
        def evaluate(
            self,
            task,
            env,
            final_answer,
        ):
            events.append("verify")

            # The environment must remain usable
            # during task verification.
            observation = env.execute(
                ToolCall(
                    "lookup",
                    {"key": "apple"},
                )
            )

            assert json.loads(
                observation
            )["value"] == 17

            return super().evaluate(
                task,
                env,
                final_answer,
            )

    trajectory = rollout_episode(
        task=task,
        policy=ScriptedPolicy([
            lookup_action("apple"),
            lookup_action("banana"),
            final_action(42),
        ]),
        env=TrackingEnv(task.records),
        verifier=TrackingVerifier(),
    )

    assert events == [
        "reset",
        "verify",
        "close",
    ]

    assert (
        "Environment is ready."
        in trajectory.prompt
    )

    assert trajectory.reward == 1.0


@pytest.mark.parametrize(
    "failure_stage",
    ["reset", "generation", "verification"],
)
def test_cleanup_on_failure(failure_stage):
    task = make_task()

    events = []

    class TrackingEnv(KVStoreEnv):
        def reset(self):
            observation = super().reset()

            if failure_stage == "reset":
                raise RuntimeError(
                    "injected failure"
                )

            return observation

        def close(self):
            events.append("close")

            super().close()

    class FailingPolicy:
        def generate(self, messages):
            raise RuntimeError(
                "injected failure"
            )

    class FailingVerifier:
        def evaluate(
            self,
            task,
            env,
            final_answer,
        ):
            raise RuntimeError(
                "injected failure"
            )

    env = TrackingEnv(task.records)

    policy = (
        FailingPolicy()
        if failure_stage == "generation"
        else ScriptedPolicy([
            final_action(42),
        ])
    )

    verifier = (
        FailingVerifier()
        if failure_stage == "verification"
        else LookupSumVerifier()
    )

    with pytest.raises(
        RuntimeError,
        match="injected failure",
    ):
        rollout_episode(
            task=task,
            policy=policy,
            env=env,
            verifier=verifier,
        )

    assert events == ["close"]

