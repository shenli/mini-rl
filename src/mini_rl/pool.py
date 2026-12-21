from concurrent.futures import (
    FIRST_COMPLETED,
    ThreadPoolExecutor,
    wait,
)
from typing import cast

from mini_rl.ipc import ProcessClient
from mini_rl.weights import WeightSnapshot
from mini_rl.workers import VersionedRollout


class RolloutPool:
    """Manage multiple rollout workers using dynamic scheduling.

    Invariants:
        - Each worker has at most one in-flight RPC.
        - All workers use the same published policy version.
        - Results are returned in the original prompt order.
        - Weight synchronization and collection never overlap.

    The coordinator must call pool methods sequentially.
    """

    def __init__(
        self,
        workers: list[ProcessClient],
    ):
        if not workers:
            raise ValueError("At least one worker is required")

        self.workers = workers
        self.policy_version: int | None = None
        self._healthy = True

    def _check_healthy(self):
        """Reject operations after a pool-level failure."""
        if not self._healthy:
            raise RuntimeError("Rollout pool has failed")

    def sync_weights(
        self,
        snapshot: WeightSnapshot,
    ) -> None:
        """Install the same policy version on every worker.

        A new version is published only after all workers
        acknowledge successful installation.
        """
        self._check_healthy()

        if (
            self.policy_version is not None
            and snapshot.version <= self.policy_version
        ):
            raise ValueError("Policy version must increase")

        try:
            for worker in self.workers:
                installed = worker.call(
                    "sync_weights",
                    snapshot,
                )

                if installed != snapshot.version:
                    raise RuntimeError(
                        "Installed policy version mismatch"
                    )

        except BaseException:
            # Some workers may already have installed the
            # new version. Do not continue with mixed versions.
            self._healthy = False
            raise

        self.policy_version = snapshot.version

    def collect_many(
        self,
        prompts: list[str],
        group_size: int = 4,
    ) -> list[VersionedRollout]:
        """Generate multiple prompt groups concurrently.

        Each prompt is an independent scheduling unit.
        A worker receives its next group as soon as its
        current group finishes.

        Results preserve input order, regardless of their
        completion order.
        """
        self._check_healthy()

        if self.policy_version is None:
            raise RuntimeError(
                "Initial weights have not been synchronized"
            )

        if not prompts:
            return []

        jobs = iter(enumerate(prompts))

        results: list[VersionedRollout | None] = [
            None
        ] * len(prompts)

        try:
            with ThreadPoolExecutor(
                max_workers=len(self.workers)
            ) as executor:

                # Future -> (worker ID, prompt index)
                pending = {}

                def schedule_next(worker_id: int):
                    """Assign the next pending group to an idle worker."""
                    job = next(jobs, None)

                    if job is None:
                        return

                    index, prompt = job

                    worker = self.workers[worker_id]

                    future = executor.submit(
                        worker.call,
                        "collect",
                        prompt,
                        group_size=group_size,
                    )

                    pending[future] = (
                        worker_id,
                        index,
                    )

                # Assign one initial task to each worker.
                for worker_id in range(len(self.workers)):
                    schedule_next(worker_id)

                while pending:
                    # Wait until any worker completes a task.
                    done, _ = wait(
                        pending,
                        return_when=FIRST_COMPLETED,
                    )

                    for future in done:
                        worker_id, index = pending.pop(
                            future
                        )

                        result = future.result()

                        if (
                            result.policy_version
                            != self.policy_version
                        ):
                            raise RuntimeError(
                                "Unexpected rollout policy version"
                            )

                        results[index] = result

                        # The worker is now idle.
                        schedule_next(worker_id)

        except BaseException:
            self._healthy = False
            raise

        if any(result is None for result in results):
            raise RuntimeError("Missing rollout results")

        return cast(
            list[VersionedRollout],
            results,
        )