import queue
import threading
import time

from concurrent.futures import (
    Future,
    ThreadPoolExecutor,
)

from dataclasses import dataclass

from typing import Callable, Protocol

from mini_rl.agent import (
    Environment,
    Task,
    Verifier,
    rollout_episode,
)

from mini_rl.agent_llm import (
    RecordingPolicy,
    TokenGeneration,
    TokenTrajectory,
)


class BatchTokenBackend(Protocol):
    """Token backend supporting batched sampling."""

    @property
    def end_token_id(self) -> int:
        ...

    def encode(self, text: str) -> list[int]:
        ...

    def decode(self, token_ids: list[int]) -> str:
        ...

    def sample_batch(
        self,
        prefixes: list[list[int]],
    ) -> list[TokenGeneration]:
        ...


@dataclass(frozen=True)
class GenerationRequest:
    """One generation request submitted by an agent episode.

    prefix:
        Exact token sequence already recorded by the agent.

    result:
        Future that receives only this request's generation.

    submitted_at:
        Timestamp used to measure queue waiting time.
    """

    prefix: tuple[int, ...]
    result: Future[TokenGeneration]
    submitted_at: float


@dataclass(frozen=True)
class BatchSchedulerStats:
    """Metrics collected by the inference scheduler."""

    requests: int
    batch_calls: int
    peak_batch_size: int
    total_queue_wait: float
    generation_time: float

    @property
    def average_batch_size(self) -> float:
        if self.batch_calls == 0:
            return 0.0

        return self.requests / self.batch_calls

    @property
    def average_queue_wait(self) -> float:
        if self.requests == 0:
            return 0.0

        return self.total_queue_wait / self.requests


class BatchingTokenBackend:
    """Multiplex concurrent agent requests onto one model.

    Agent threads call sample() and wait on their own Future.

    A dedicated inference thread:
        1. Collects requests from a FIFO queue.
        2. Forms a generation batch.
        3. Executes the shared model exactly once per batch.
        4. Returns each response to its corresponding Future.

    Only the inference thread performs model generation.
    """

    def __init__(
        self,
        backend: BatchTokenBackend,
        max_batch_size: int,
        batch_wait_ms: float = 5.0,
    ):
        if max_batch_size <= 0:
            raise ValueError(
                "max_batch_size must be positive"
            )

        if batch_wait_ms < 0:
            raise ValueError(
                "batch_wait_ms must be non-negative"
            )

        self._backend = backend
        self._max_batch_size = max_batch_size
        self._batch_wait_s = batch_wait_ms / 1000.0

        # None is a shutdown sentinel.
        self._requests: queue.Queue[
            GenerationRequest | None
        ] = queue.Queue()

        self._state_lock = threading.Lock()
        self._tokenizer_lock = threading.Lock()

        self._closed = False

        self._request_count = 0
        self._batch_calls = 0
        self._peak_batch_size = 0
        self._total_queue_wait = 0.0
        self._generation_time = 0.0

        self._thread = threading.Thread(
            target=self._run,
            name="agent-inference-scheduler",
        )

        self._thread.start()

    @property
    def end_token_id(self) -> int:
        return self._backend.end_token_id

    def encode(self, text: str) -> list[int]:
        """Serialize access to the shared tokenizer."""
        with self._tokenizer_lock:
            return self._backend.encode(text)

    def decode(self, token_ids: list[int]) -> str:
        """Serialize access to the shared tokenizer."""
        with self._tokenizer_lock:
            return self._backend.decode(token_ids)

    def sample(
        self,
        prefix: list[int],
    ) -> TokenGeneration:
        """Submit a generation request and wait for its result.

        The caller waits without directly occupying the GPU.

        Other agent threads can submit requests or execute
        their own tools while this request is pending.
        """
        future: Future[TokenGeneration] = Future()

        request = GenerationRequest(
            prefix=tuple(prefix),
            result=future,
            submitted_at=time.perf_counter(),
        )

        with self._state_lock:
            if self._closed:
                raise RuntimeError(
                    "Inference scheduler is closed"
                )

            self._requests.put(request)

        # Only this agent thread blocks.
        # The inference scheduler and all other agents
        # remain free to make progress.
        return future.result()

    def _run(self):
        """Run the inference scheduler's batch execution loop."""
        while True:

            # Block until at least one generation request arrives.
            first = self._requests.get()

            if first is None:
                return

            requests = [first]

            # Start a short batching window. This gives other
            # ready agents time to submit their generation requests.
            deadline = (
                time.perf_counter() + self._batch_wait_s
            )

            stop_after_batch = False

            while len(requests) < self._max_batch_size:

                remaining = max(
                    0.0,
                    deadline - time.perf_counter(),
                )

                try:
                    request = self._requests.get(
                        timeout=remaining
                    )
                except queue.Empty:
                    break

                if request is None:
                    stop_after_batch = True
                    break

                requests.append(request)

            self._execute_batch(requests)

            if stop_after_batch:
                return

    def _execute_batch(
        self,
        requests: list[GenerationRequest],
    ):
        """Execute one GPU batch and resolve its request Futures.

        Each result is routed back to the matching request.

        If generation fails, all requests in this batch receive
        the exception instead of waiting indefinitely.
        """
        start = time.perf_counter()

        self._request_count += len(requests)
        self._batch_calls += 1

        self._peak_batch_size = max(
            self._peak_batch_size,
            len(requests),
        )

        self._total_queue_wait += sum(
            start - request.submitted_at
            for request in requests
        )

        try:
            results = self._backend.sample_batch(
                [
                    list(request.prefix)
                    for request in requests
                ]
            )

            if len(results) != len(requests):
                raise RuntimeError(
                    "Backend returned an incorrect "
                    "number of generation results"
                )

        except Exception as exc:

            # Every submitted request must eventually complete,
            # including requests that failed during generation.
            for request in requests:
                request.result.set_exception(exc)

        else:
            for request, result in zip(
                requests,
                results,
                strict=True,
            ):
                request.result.set_result(result)

        finally:
            self._generation_time += (
                time.perf_counter() - start
            )

    def stats(self) -> BatchSchedulerStats:
        """Return final metrics after the scheduler is closed."""
        return BatchSchedulerStats(
            requests=self._request_count,
            batch_calls=self._batch_calls,
            peak_batch_size=self._peak_batch_size,
            total_queue_wait=self._total_queue_wait,
            generation_time=self._generation_time,
        )

    def close(self):
        """Stop accepting requests and drain queued work.

        The shutdown sentinel is inserted after existing
        requests. The inference thread exits after processing
        those requests.
        """
        with self._state_lock:
            if not self._closed:
                self._closed = True
                self._requests.put(None)

        self._thread.join()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def collect_agent_group_concurrent(
    task: Task,
    backend: BatchTokenBackend,
    env_factory: Callable[[], Environment],
    verifier: Verifier,
    group_size: int,
    max_turns: int,
    *,
    max_concurrent_episodes: int,
    max_batch_size: int,
    batch_wait_ms: float = 5.0,
) -> tuple[
    list[TokenTrajectory],
    BatchSchedulerStats,
]:
    """Collect independent agent episodes concurrently.

    All episodes belong to the same GRPO task group.

    Each episode owns:
        - An independent environment instance.
        - Its own conversation history.
        - Its own RecordingPolicy.
        - Its own trajectory and token history.

    All episodes share:
        - One inference scheduler.
        - The same model weights.
        - The same behavior-policy configuration.

    The verifier must support concurrent use. Our current
    LookupSumVerifier is stateless.

    Return trajectories in submission order, regardless of
    their actual completion order.

    IMPORTANT:
        Model weights must remain unchanged until every
        episode in this group has completed.
    """
    if group_size <= 0:
        raise ValueError("group_size must be positive")

    if max_concurrent_episodes <= 0:
        raise ValueError(
            "max_concurrent_episodes must be positive"
        )

    with BatchingTokenBackend(
        backend=backend,
        max_batch_size=max_batch_size,
        batch_wait_ms=batch_wait_ms,
    ) as shared_backend:

        def run_episode() -> TokenTrajectory:
            """Execute one independent agent session."""

            # RecordingPolicy owns per-episode token history.
            # It must never be shared between episodes.
            policy = RecordingPolicy(shared_backend)

            trajectory = rollout_episode(
                task=task,
                policy=policy,
                env=env_factory(),
                verifier=verifier,
                max_turns=max_turns,
            )

            return policy.finish(trajectory)

        with ThreadPoolExecutor(
            max_workers=min(
                max_concurrent_episodes,
                group_size,
            ),
        ) as executor:

            futures = [
                executor.submit(run_episode)
                for _ in range(group_size)
            ]

            # Preserve the original submission order.
            # Waiting in this order does not prevent the
            # already-submitted episodes from running concurrently.
            trajectories = [
                future.result()
                for future in futures
            ]

    # All episode threads and the inference scheduler have
    # finished before the trainer can update model weights.
    return trajectories, shared_backend.stats()