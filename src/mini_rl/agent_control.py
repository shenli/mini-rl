from concurrent.futures import Future
from dataclasses import dataclass
from threading import Event
from typing import TypeVar


class RolloutCancelled(Exception):
    """Raised when a rollout is cooperatively cancelled."""


class CancellationToken:
    """Thread-safe, one-way cancellation signal.

    All trajectories within the same group share one token.
    Once cancelled, the token must never be reset or reused.

    Cancellation is cooperative: workers stop at explicit
    checkpoints rather than being forcibly terminated.
    """

    def __init__(self) -> None:
        self._event = Event()

    @property
    def cancelled(self) -> bool:
        """Return whether cancellation has been requested."""
        return self._event.is_set()

    def cancel(self) -> None:
        """Request cancellation.

        This operation is thread-safe and idempotent.
        """
        self._event.set()

    def checkpoint(self) -> None:
        """Stop execution if cancellation has been requested."""
        if self.cancelled:
            raise RolloutCancelled("Rollout was cancelled")


@dataclass(frozen=True)
class AdmissionBudget:
    """Conservative speculation budget for asynchronous RL.

    The budget limits the total number of outstanding groups:

        ready + active + leased_by_trainer

    A group leased by the trainer still occupies a budget slot
    until the training result is published.
    """

    groups_per_step: int
    max_policy_lag: int

    def __post_init__(self) -> None:
        if self.groups_per_step <= 0:
            raise ValueError("groups_per_step must be positive")

        if self.max_policy_lag < 0:
            raise ValueError("max_policy_lag must be non-negative")

    def limit(
        self,
        trainer_version: int,
        rollout_version: int,
    ) -> int:
        """Calculate the allowed outstanding group count.

        Example:
            groups_per_step = 2
            max_policy_lag = 1
            trainer_version = 5
            rollout_version = 5

            budget = 2 * (1 - 0 + 1) = 4
        """
        lag = trainer_version - rollout_version

        if lag < 0:
            raise ValueError("Rollout version is ahead of trainer")

        remaining_batches = max(
            0,
            self.max_policy_lag - lag + 1,
        )

        return self.groups_per_step * remaining_batches

    def can_admit(
        self,
        *,
        trainer_version: int,
        rollout_version: int,
        ready: int,
        active: int,
        training: int,
    ) -> bool:
        """Check whether one additional group can be admitted."""
        outstanding = ready + active + training

        return outstanding < self.limit(
            trainer_version,
            rollout_version,
        )


T = TypeVar("T")


def collect_group_results(
    futures: tuple[Future[T], ...],
) -> tuple[T, ...] | None:
    """Collect the results of a fully settled group.

    The caller must wait until every future has completed.

    If any trajectory was cancelled, discard the entire group.
    Unexpected exceptions must still propagate to the runtime,
    even when another trajectory was cancelled.
    """
    if not all(future.done() for future in futures):
        raise RuntimeError("Group still has unfinished futures")

    results: list[T] = []
    cancelled = False

    for future in futures:
        try:
            results.append(future.result())
        except RolloutCancelled:
            cancelled = True

    if cancelled:
        return None

    return tuple(results)