import json
import random

from mini_rl.agent import (
    Message,
    rollout_agent_group,
)

from mini_rl.lookup_env import (
    KVStoreEnv,
    LookupSumTask,
    LookupSumVerifier,
)


class DemoPolicy:
    """A simple scripted policy for environment testing.

    The policy knows which keys are requested, but
    does not know their values.

    It reads values from tool observations.

    To simulate imperfect agent behavior, it may
    submit an answer after reading only one key.

    This is not an LLM and has no trainable parameters.
    """

    def __init__(
        self,
        keys: tuple[str, str],
        seed: int = 42,
    ):
        self.keys = keys
        self.rng = random.Random(seed)

    def generate(
        self,
        messages: tuple[Message, ...],
    ) -> str:
        """Choose an action based on tool observations."""
        values: dict[str, int] = {}

        # Recover previously observed values
        # from the conversation history.
        for message in messages:
            if message.role != "tool":
                continue

            observation = json.loads(
                message.content
            )

            if observation.get("ok"):
                values[
                    observation["key"]
                ] = observation["value"]

        # All required information is available.
        if all(
            key in values
            for key in self.keys
        ):
            return json.dumps({
                "type": "final",
                "answer": sum(
                    values[key]
                    for key in self.keys
                ),
            })

        # Simulate an incorrect policy that
        # sometimes answers prematurely.
        if (
            len(values) == 1
            and self.rng.random() < 0.5
        ):
            return json.dumps({
                "type": "final",
                "answer": sum(values.values()),
            })

        # Find the next missing value.
        for key in self.keys:
            if key not in values:
                return json.dumps({
                    "type": "tool_call",
                    "name": "lookup",
                    "arguments": {
                        "key": key,
                    },
                })

        raise RuntimeError("Unreachable")


def main():
    # Task specification.
    task = LookupSumTask(
        keys=("apple", "banana"),
        records=(
            ("apple", 17),
            ("banana", 25),
            ("orange", 93),
        ),
    )

    # Model-independent fake policy.
    policy = DemoPolicy(
        keys=task.keys,
        seed=42,
    )

    # Independent reward evaluator.
    verifier = LookupSumVerifier()

    # Each trajectory gets a fresh environment.
    group = rollout_agent_group(
        task=task,
        policy=policy,
        env_factory=lambda: KVStoreEnv(
            task.records
        ),
        verifier=verifier,
        group_size=4,
        max_turns=6,
    )

    print("=== Initial Prompt ===")
    print(group.trajectories[0].prompt)

    for i, trajectory in enumerate(
        group.trajectories
    ):
        print(f"\n=== Trajectory {i} ===")

        for turn_id, turn in enumerate(
            trajectory.turns
        ):
            print(f"\nTurn {turn_id}")

            print(
                f"  Action: {turn.raw_output}"
            )

            print(
                f"  Observation: {turn.observation}"
            )

        print(
            f"\nFinal answer: "
            f"{trajectory.final_answer}"
        )

        print(
            f"Total reward: {trajectory.reward}"
        )

        print(
            f"Terminated: {trajectory.terminated}, "
            f"Truncated: {trajectory.truncated}"
        )

    print("\n=== Group Summary ===")
    print(f"Rewards: {group.rewards}")

    mean_reward = (
        sum(group.rewards)
        / len(group.rewards)
    )

    print(f"Mean reward: {mean_reward:.3f}")


if __name__ == "__main__":
    main()