import json

from dataclasses import dataclass

from mini_rl.agent import (
    Environment,
    FinalAnswer,
    Task,
    ToolCall,
    ToolSpec,
    error_observation,
)


@dataclass(frozen=True)
class LookupSumTask:
    """Immutable specification of a lookup-and-sum task.

    keys:
        Two keys whose corresponding values
        should be added together.

    records:
        Initial environment configuration.

    The instruction exposes the required keys
    but does not expose their stored values.
    """

    keys: tuple[str, str]
    records: tuple[tuple[str, int], ...]

    def __post_init__(self):
        """Validate the task specification."""
        store = dict(self.records)

        if len(store) != len(self.records):
            raise ValueError("Duplicate keys")

        if (
            len(self.keys) != 2
            or self.keys[0] == self.keys[1]
            or any(
                key not in store
                for key in self.keys
            )
        ):
            raise ValueError(
                "Expected two distinct existing keys"
            )

    @property
    def instruction(self) -> str:
        """Describe the lookup task and its constraints."""
        left, right = self.keys

        return (
            f"Find the values of {left!r} and {right!r} "
            "in the key-value store, then calculate their sum.\n"
            f"First, use lookup to retrieve {left!r}.\n"
            f"Then, use lookup to retrieve {right!r}.\n"
            "Wait for each tool result before continuing.\n"
            "Only submit the final answer after obtaining "
            "both values.\n"
            "The values are hidden. Do not guess them."
        )


class KVStoreEnv:
    """A generic read-only key-value environment.

    The environment knows only its underlying data
    and supported tools.

    It does not know:

        - Which keys the task requires.
        - The expected final answer.
        - How to calculate the task reward.
        - How to construct an LLM prompt.

    A fresh copy of the initial records is created
    on every reset.
    """

    def __init__(
        self,
        records: tuple[tuple[str, int], ...],
    ):
        self._records = tuple(records)

        if len(dict(self._records)) != len(self._records):
            raise ValueError("Duplicate keys")

        self._store: dict[str, int] = {}
        self._active = False

        self.successful_lookups = 0

    def reset(self) -> str | None:
        """Restore the initial key-value state.

        This environment does not need to expose
        an initial observation.

        Values are revealed only through tool calls.
        """
        self._store = dict(self._records)

        self._active = True
        self.successful_lookups = 0

        return None

    def tools(self) -> tuple[ToolSpec, ...]:
        """Describe the tools supported by this environment."""
        return (
            ToolSpec(
                name="lookup",
                description=(
                    "Read an integer value for a key."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "key": {
                            "type": "string",
                        },
                    },
                    "required": ["key"],
                    "additionalProperties": False,
                },
            ),
        )

    def execute(
        self,
        call: ToolCall,
    ) -> str:
        """Dispatch and execute an allowed tool call.

        Recoverable errors are returned as JSON
        observations instead of raising exceptions.
        """
        if not self._active:
            raise RuntimeError(
                "Environment is not active"
            )

        if call.name != "lookup":
            return error_observation(
                "unknown_tool"
            )

        key = call.arguments.get("key")

        if (
            set(call.arguments) != {"key"}
            or not isinstance(key, str)
        ):
            return error_observation(
                "invalid_arguments"
            )

        if key not in self._store:
            return error_observation(
                "unknown_key"
            )

        self.successful_lookups += 1

        return json.dumps({
            "ok": True,
            "key": key,
            "value": self._store[key],
        })

    def close(self) -> None:
        """Release episode-local environment state.

        Closing an already closed environment is safe.
        Metrics remain available for inspection.
        """
        self._store.clear()
        self._active = False


class LookupSumVerifier:
    """Verify the final answer of a lookup-and-sum task.

    The expected answer is calculated independently
    from the task's immutable initial records.

    Since the environment is read-only, there is no
    need to inspect its runtime state for this task.

    A truncated episode receives zero reward.
    """

    def evaluate(
        self,
        task: Task,
        env: Environment,
        final_answer: FinalAnswer | None,
    ) -> float:
        """Return 1.0 for a correct answer, otherwise 0.0."""
        if not isinstance(task, LookupSumTask):
            raise TypeError(
                "Expected LookupSumTask"
            )

        if final_answer is None:
            return 0.0

        records = dict(task.records)

        expected = sum(
            records[key]
            for key in task.keys
        )

        return float(
            final_answer.answer == expected
        )