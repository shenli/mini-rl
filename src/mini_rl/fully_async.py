from collections import deque
from dataclasses import dataclass, replace
from threading import Condition, Thread
from typing import Iterable

import math
import time

from mini_rl.math_env import MathProblem
from mini_rl.pool import RolloutPool
from mini_rl.weights import WeightSnapshot
from mini_rl.workers import VersionedRollout


@dataclass(frozen=True)
class BufferedGroup:
    """A completed rollout group waiting for training.

    All responses in a group belong to the same prompt
    and were generated using the same policy version.

    The rollout tensors are stored on CPU.
    """

    group_id: int
    rollout: VersionedRollout
    rewards: list[float]
    token_count: int

    @property
    def policy_version(self) -> int:
        return self.rollout.policy_version


@dataclass
class RuntimeStats:
    submitted: int = 0
    generated: int = 0
    filtered: int = 0
    stale_dropped: int = 0
    consumed: int = 0
    shutdown_dropped: int = 0

    generated_tokens: int = 0
    consumed_tokens: int = 0

    reward_sum: float = 0.0
    trajectories: int = 0

    backpressure_waits: int = 0
    peak_reserved: int = 0

    buffered: int = 0
    in_flight: int = 0


def has_learning_signal(rewards: list[float]) -> bool:
    """Check whether a group has non-uniform rewards.

    When every response receives the same reward,
    group-relative advantages are all zero.

    This exact comparison is sufficient for our
    binary-reward math environment.
    """
    if not rewards:
        raise ValueError("Empty reward group")

    if not all(math.isfinite(r) for r in rewards):
        raise ValueError("Non-finite reward")

    return any(r != rewards[0] for r in rewards)

class AsyncRolloutRuntime:
    """Continuously produce rollout groups for a trainer.

    Each rollout worker has a dedicated producer thread.

    A shared, bounded buffer decouples rollout production
    from training consumption.

    Public lifecycle methods are called by one coordinator.
    All shared runtime state is protected by a Condition.

    Capacity invariant:

        buffered_groups + in_flight_groups <= capacity
    """

    def __init__(
        self,
        pool: RolloutPool,
        problems: Iterable[MathProblem],
        group_size: int = 4,
        capacity: int = 16,
        max_policy_lag: int = 1,
        dynamic_filter: bool = True,
    ):
        if not pool.workers:
            raise ValueError("No rollout workers")

        if group_size < 2:
            raise ValueError("group_size must be >= 2")

        if capacity < 1:
            raise ValueError("capacity must be positive")

        if max_policy_lag < 0:
            raise ValueError("max_policy_lag must be >= 0")

        self.pool = pool
        self.group_size = group_size
        self.capacity = capacity
        self.max_policy_lag = max_policy_lag
        self.dynamic_filter = dynamic_filter

        self._source = iter(problems)

        self._cv = Condition()
        self._queue: deque[BufferedGroup] = deque()

        self._threads: list[Thread] = []
        self._stats = RuntimeStats()

        self._inflight = 0
        self._next_group_id = 0
        self._version: int | None = None

        self._started = False
        self._paused = False
        self._stopped = False
        self._exhausted = False

        self._error: BaseException | None = None

    def start(self, snapshot: WeightSnapshot) -> None:
        """Install the initial policy and start all producers.

        No rollout may start before every worker has
        acknowledged the initial weight snapshot.
        """
        if self._started or self._stopped:
            raise RuntimeError("Runtime cannot be started")

        self.pool.sync_weights(snapshot)

        with self._cv:
            self._version = snapshot.version
            self._started = True

        for i, worker in enumerate(self.pool.workers):
            thread = Thread(
                target=self._produce,
                args=(worker,),
                name=f"rollout-producer-{i}",
            )

            thread.start()
            self._threads.append(thread)

    def _fail_locked(self, error: BaseException) -> None:
        """Fail-stop the runtime and wake blocked threads.

        The caller must hold self._cv.
        """
        if self._error is None:
            self._error = error

        self._stopped = True
        self._cv.notify_all()

    def _check_running_locked(self) -> None:
        """Validate runtime state while holding self._cv."""
        if self._error is not None:
            raise RuntimeError(
                "Rollout runtime failed"
            ) from self._error

        if not self._started or self._stopped:
            raise RuntimeError("Runtime is not running")

    def _reserve(
        self,
    ) -> tuple[int, MathProblem, int] | None:
        """Reserve capacity before launching a rollout.

        The reservation covers both generation and reward
        evaluation. It guarantees that a completed group
        can enter the buffer without blocking.

        Returns:
            (group_id, problem, policy_version), or None
            when the producer should exit.
        """
        with self._cv:
            while (
                not self._stopped
                and not self._exhausted
            ):
                reserved = (
                    len(self._queue) + self._inflight
                )

                if (
                    not self._paused
                    and reserved < self.capacity
                ):
                    break

                if not self._paused:
                    self._stats.backpressure_waits += 1

                # Releases the lock while waiting.
                self._cv.wait()

            if self._stopped or self._exhausted:
                return None

            try:
                problem = next(self._source)
            except StopIteration:
                self._exhausted = True
                self._cv.notify_all()
                return None
            except Exception as error:
                self._fail_locked(error)
                return None

            group_id = self._next_group_id
            self._next_group_id += 1

            assert self._version is not None

            self._inflight += 1
            self._stats.submitted += 1

            reserved = (
                len(self._queue) + self._inflight
            )

            self._stats.peak_reserved = max(
                self._stats.peak_reserved,
                reserved,
            )

            return group_id, problem, self._version

    def _produce(self, worker) -> None:
        """Continuously generate and publish rollout groups.

        This thread owns collection RPCs for one worker.

        Generation and reward evaluation run outside
        the shared lock.

        Each reservation is released exactly once,
        either by publishing, filtering, or failure.
        """
        while True:
            job = self._reserve()

            if job is None:
                return

            group_id, problem, version = job

            try:
                rollout = worker.call(
                    "collect",
                    problem.prompt,
                    group_size=self.group_size,
                )

                if rollout.policy_version != version:
                    raise RuntimeError(
                        "Unexpected rollout policy version"
                    )

                responses = rollout.batch.responses

                if len(responses) != self.group_size:
                    raise RuntimeError(
                        "Unexpected rollout group size"
                    )

                # Reward evaluation does not require
                # an autograd computation graph.
                rewards = [
                    problem.reward(response)
                    for response in responses
                ]

                learning_signal = has_learning_signal(
                    rewards
                )

                token_count = int(
                    rollout.batch.response_mask.sum().item()
                )

                group = BufferedGroup(
                    group_id=group_id,
                    rollout=rollout,
                    rewards=rewards,
                    token_count=token_count,
                )

            except Exception as error:
                with self._cv:
                    self._inflight -= 1
                    self._fail_locked(error)

                return

            with self._cv:
                # Convert the in-flight reservation
                # into a buffered group, or release it.
                self._inflight -= 1

                self._stats.generated += 1
                self._stats.generated_tokens += token_count

                self._stats.reward_sum += sum(rewards)
                self._stats.trajectories += len(rewards)

                if self._stopped:
                    self._stats.shutdown_dropped += 1

                elif (
                    self.dynamic_filter
                    and not learning_signal
                ):
                    self._stats.filtered += 1

                else:
                    self._queue.append(group)

                assert (
                    len(self._queue) + self._inflight
                    <= self.capacity
                )

                self._cv.notify_all()
    
    def take_batch(
        self,
        num_groups: int,
        trainer_version: int,
        timeout: float = 120.0,
    ) -> list[BufferedGroup]:
        """Wait until enough valid groups are available.

        Groups are consumed in completion order (FIFO).
        A training batch may contain multiple policy
        versions, subject to the configured lag limit.

        This method does not return a partial batch.
        """
        if not 1 <= num_groups <= self.capacity:
            raise ValueError("Invalid training batch size")

        if timeout <= 0:
            raise ValueError("timeout must be positive")

        deadline = time.monotonic() + timeout

        with self._cv:
            while True:
                self._check_running_locked()

                if trainer_version != self._version:
                    raise RuntimeError(
                        "Trainer and published rollout "
                        "versions are inconsistent"
                    )

                if len(self._queue) >= num_groups:
                    groups = [
                        self._queue.popleft()
                        for _ in range(num_groups)
                    ]

                    for group in groups:
                        lag = (
                            trainer_version
                            - group.policy_version
                        )

                        assert 0 <= lag <= self.max_policy_lag

                    self._stats.consumed += len(groups)

                    self._stats.consumed_tokens += sum(
                        group.token_count
                        for group in groups
                    )

                    # Free buffer capacity and wake producers.
                    self._cv.notify_all()

                    return groups

                if (
                    self._exhausted
                    and self._inflight == 0
                ):
                    raise RuntimeError(
                        "Prompt source exhausted before "
                        "enough valid groups were collected: "
                        f"buffered={len(self._queue)}, "
                        f"required={num_groups}, "
                        f"filtered={self._stats.filtered}"
                    )

                remaining = deadline - time.monotonic()

                if remaining <= 0:
                    raise TimeoutError(
                        "Timed out waiting for rollout groups: "
                        f"buffered={len(self._queue)}, "
                        f"in_flight={self._inflight}, "
                        f"filtered={self._stats.filtered}"
                    )

                self._cv.wait(timeout=remaining)


    def sync_weights(
        self,
        snapshot: WeightSnapshot,
    ) -> None:
        """Safely publish a new policy to all rollout workers.

        Protocol:
            1. Pause admission of new rollout jobs.
            2. Drain all in-flight jobs.
            3. Synchronize weights and wait for ACKs.
            4. Remove stale buffered groups.
            5. Resume rollout production.

        No collection RPC can overlap with weight
        synchronization on the same worker.
        """
        with self._cv:
            self._check_running_locked()

            assert self._version is not None

            if snapshot.version <= self._version:
                raise ValueError(
                    "Policy version must increase"
                )

            # Phase 1: stop admitting new rollout jobs.
            self._paused = True
            self._cv.notify_all()

            # Phase 2: wait for all existing jobs to finish.
            while self._inflight > 0:
                self._check_running_locked()
                self._cv.wait()

            self._check_running_locked()

        # Phase 3: synchronize weights outside the lock.
        #
        # All producers are paused, so no worker is
        # executing a collection RPC at this point.
        try:
            self.pool.sync_weights(snapshot)

        except Exception as error:
            with self._cv:
                self._fail_locked(error)

            raise

        with self._cv:
            self._version = snapshot.version

            # Phase 4: remove groups that are too old.
            retained = deque()

            for group in self._queue:
                lag = (
                    self._version
                    - group.policy_version
                )

                assert lag >= 0

                if lag > self.max_policy_lag:
                    self._stats.stale_dropped += 1
                else:
                    retained.append(group)

            self._queue = retained

            # Phase 5: resume production with new weights.
            self._paused = False
            self._cv.notify_all()

    
    def stats(self) -> RuntimeStats:
        """Return a consistent snapshot of runtime metrics."""
        with self._cv:
            return replace(
                self._stats,
                buffered=len(self._queue),
                in_flight=self._inflight,
            )

    def close(self) -> None:
        """Stop producers and wait for outstanding jobs.

        Existing RPCs are allowed to finish. This is
        graceful shutdown, not immediate cancellation.
        """
        with self._cv:
            self._stopped = True
            self._cv.notify_all()

        # Do not hold the condition lock while joining.
        # Producers need the lock to finish their jobs.
        for thread in self._threads:
            thread.join()

        with self._cv:
            self._stats.shutdown_dropped += len(
                self._queue
            )
            self._queue.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()