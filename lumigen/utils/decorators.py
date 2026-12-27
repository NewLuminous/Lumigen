from __future__ import annotations
import typing as t
import functools
import time
import logging
import queue
import threading

_logger = logging.getLogger(__name__)


class _DaemonWorker(threading.Thread):
    """Reusable daemon worker thread that executes timeout-guarded tasks and returns to its pool."""

    def __init__(self, pool: _DaemonWorkerPool):
        super().__init__(daemon=True, name="TimeoutProxyWorker")
        self._pool = pool
        self._inbox: queue.Queue = queue.Queue(maxsize=1)

    def submit(self, job: t.Tuple[t.Callable, tuple, dict, threading.Event, t.Dict[str, t.Any]]) -> None:
        self._inbox.put(job)

    def run(self) -> None:
        while True:
            func, args, kwargs, done_event, box = self._inbox.get()
            try:
                box["result"] = func(*args, **kwargs)
            except BaseException as e:
                box["exception"] = e
            finally:
                done_event.set()
            if not self._pool.release(self):
                return


class _DaemonWorkerPool:
    """Bounded pool of idle daemon threads for TimeoutProxy (avoids thread-per-call overhead)."""

    def __init__(self, max_idle: int = 8):
        self._max_idle = max_idle
        self._lock = threading.Lock()
        self._idle: t.List[_DaemonWorker] = []

    def acquire(self) -> _DaemonWorker:
        with self._lock:
            if self._idle:
                return self._idle.pop()
        worker = _DaemonWorker(self)
        worker.start()
        return worker

    def release(self, worker: _DaemonWorker) -> bool:
        with self._lock:
            if len(self._idle) >= self._max_idle:
                return False
            self._idle.append(worker)
            return True


_TIMEOUT_WORKER_POOL = _DaemonWorkerPool()


def timer_func(func):
    """A decorator that logs the execution time of a function."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        t1 = time.perf_counter()
        result = func(*args, **kwargs)
        t2 = time.perf_counter()
        _logger.debug(f'{func.__name__}() executed in {(t2-t1):.6f}s')
        return result
    return wrapper

class TimeoutProxy:
    """
    A middleware proxy that intercepts method calls to a target object
    and executes them in a daemon thread with a strict timeout.
    """
    def __init__(
        self,
        target: t.Any,
        timeout_seconds: int,
        bypass_methods: t.Optional[t.Collection[str]] = None,
    ):
        self._target = target
        self._timeout_seconds = timeout_seconds
        self._bypass_methods: t.FrozenSet[str] = frozenset(bypass_methods or ())

    def __getattr__(self, name: str) -> t.Any:
        attr = getattr(self._target, name)

        if callable(attr) and name not in self._bypass_methods and self._timeout_seconds > 0:
            @functools.wraps(attr)
            def timeout_wrapper(*args, **kwargs):
                return self._call_with_timeout(attr, *args, **kwargs)
            return timeout_wrapper

        return attr

    def _call_with_timeout(self, func: t.Callable, *args, **kwargs) -> t.Any:
        done_event = threading.Event()
        box: t.Dict[str, t.Any] = {"result": None, "exception": None}
        worker = _TIMEOUT_WORKER_POOL.acquire()
        worker.submit((func, args, kwargs, done_event, box))

        if not done_event.wait(timeout=self._timeout_seconds):
            op_name = (
                getattr(func, "__name__", None)
                or getattr(getattr(func, "func", None), "__name__", None)
                or type(func).__name__
            )
            raise TimeoutError(
                f"Operation '{op_name}' timed out after {self._timeout_seconds}s."
            )

        if box["exception"] is not None:
            raise box["exception"]

        return box["result"]