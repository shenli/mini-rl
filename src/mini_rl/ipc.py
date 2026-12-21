import traceback

from dataclasses import dataclass
from multiprocessing.connection import Connection
from typing import Any, Callable

import torch.multiprocessing as mp


@dataclass
class Request:
    """A remote method invocation."""

    request_id: int
    method: str
    args: tuple
    kwargs: dict


@dataclass
class Response:
    """Result or error of a remote method invocation.

    The request ID must match the corresponding request.
    """

    request_id: int
    result: Any = None
    error: str | None = None


class RemoteError(RuntimeError):
    """An exception raised inside a worker process."""


def serve(
    conn: Connection,
    factory: Callable,
    factory_args: tuple,
) -> None:
    """Run a request/response loop inside a child process.

    The factory creates the worker and its allowed RPC handlers
    inside this process, rather than in the parent process.

    Request ID 0 is reserved for the startup handshake.

    Requests are executed sequentially. On a handler error,
    the worker reports the error and exits (fail-stop behavior).
    """
    try:
        # Initialize worker-owned resources in the child process.
        try:
            handlers = factory(*factory_args)
        except Exception:
            conn.send(
                Response(
                    request_id=0,
                    error=traceback.format_exc(),
                )
            )
            return

        # Notify the coordinator that initialization succeeded.
        conn.send(Response(request_id=0))

        while True:
            # Block until the coordinator sends a request.
            request: Request = conn.recv()

            if request.method == "shutdown":
                conn.send(
                    Response(request.request_id)
                )
                return

            try:
                handler = handlers[request.method]

                result = handler(
                    *request.args,
                    **request.kwargs,
                )

            except Exception:
                conn.send(
                    Response(
                        request_id=request.request_id,
                        error=traceback.format_exc(),
                    )
                )
                return

            conn.send(
                Response(
                    request_id=request.request_id,
                    result=result,
                )
            )

    except (EOFError, OSError):
        # The peer closed or lost the connection.
        pass

    finally:
        conn.close()


class ProcessClient:
    """Synchronous RPC client for a dedicated worker process.

    Invariants:
        - One worker process per client.
        - At most one in-flight request.
        - Request IDs increase monotonically.
        - The client is closed after an RPC failure or timeout.

    This class is not thread-safe.
    """

    def __init__(
        self,
        factory: Callable,
        factory_args: tuple = (),
        startup_timeout: float = 600,
        timeout: float = 300,
    ):
        self.timeout = timeout
        self._closed = False
        self._next_id = 1

        ctx = mp.get_context("spawn")

        self._conn, child_conn = ctx.Pipe(
            duplex=True
        )

        self._process = ctx.Process(
            target=serve,
            args=(
                child_conn,
                factory,
                factory_args,
            ),
        )

        try:
            try:
                self._process.start()
            finally:
                # The parent must not keep the child's endpoint.
                child_conn.close()

            # Wait until worker initialization has completed.
            self._receive(
                expected_id=0,
                timeout=startup_timeout,
            )

        except BaseException:
            self._stop()
            raise

    @property
    def pid(self) -> int | None:
        """Return the worker process ID."""
        return self._process.pid

    @property
    def is_alive(self) -> bool:
        """Return whether the worker process is still alive."""
        return self._process.is_alive()

    def _receive(
        self,
        expected_id: int,
        timeout: float,
    ) -> Any:
        """Wait for and validate a response.

        The timeout is a response-readiness timeout,
        not a hard end-to-end RPC deadline.
        """
        if not self._conn.poll(timeout):
            raise TimeoutError(
                f"Worker {self.pid}: "
                f"request {expected_id} timed out"
            )

        try:
            response = self._conn.recv()
        except (EOFError, OSError) as exc:
            raise RuntimeError(
                f"Worker {self.pid} disconnected"
            ) from exc

        if not isinstance(response, Response):
            raise RuntimeError("Invalid RPC response")

        if response.request_id != expected_id:
            raise RuntimeError(
                "Response request ID mismatch"
            )

        if response.error is not None:
            raise RemoteError(response.error)

        return response.result

    def call(
        self,
        method: str,
        *args,
        timeout: float | None = None,
        **kwargs,
    ) -> Any:
        """Execute a method in the worker and wait for its result.

        Never retry a failed request automatically: the remote
        operation may already have modified worker state.
        """
        if self._closed:
            raise RuntimeError("RPC client is closed")

        request_id = self._next_id
        self._next_id += 1

        request = Request(
            request_id=request_id,
            method=method,
            args=args,
            kwargs=kwargs,
        )

        try:
            self._conn.send(request)

            return self._receive(
                expected_id=request_id,
                timeout=(
                    self.timeout
                    if timeout is None
                    else timeout
                ),
            )

        except BaseException:
            self._stop()
            raise

    def _stop(self) -> None:
        """Close the connection and reclaim the child process.

        Attempt a short join first, then terminate or kill
        a worker that fails to exit.
        """
        if self._closed:
            return

        self._closed = True
        self._conn.close()

        if self._process.pid is None:
            return

        self._process.join(timeout=1)

        if self._process.is_alive():
            self._process.terminate()
            self._process.join(timeout=5)

        if self._process.is_alive():
            self._process.kill()
            self._process.join(timeout=5)

    def close(self) -> None:
        """Request graceful shutdown and release worker resources."""
        if self._closed:
            return

        try:
            if self._process.is_alive():
                self.call("shutdown", timeout=5)

        except Exception:
            # Fall back to process termination during cleanup.
            pass

        finally:
            self._stop()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, tb):
        self.close()