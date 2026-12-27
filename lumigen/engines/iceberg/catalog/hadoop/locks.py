"""Lock manager abstraction mirroring Apache Iceberg's ``LockManagers``."""

from __future__ import annotations

import importlib
import inspect
import logging
import threading
import time
import typing as t
from abc import ABC, abstractmethod
from dataclasses import dataclass

logger = logging.getLogger(__name__)

LOCK_IMPL = "lock-impl"
PY_LOCK_IMPL = "py-lock-impl"
LOCK_ACQUIRE_TIMEOUT_MS = "lock.acquire-timeout-ms"
LOCK_ACQUIRE_TIMEOUT_MS_DEFAULT = 180_000
LOCK_ACQUIRE_INTERVAL_MS = "lock.acquire-interval-ms"
LOCK_ACQUIRE_INTERVAL_MS_DEFAULT = 5_000
LOCK_HEARTBEAT_INTERVAL_MS = "lock.heartbeat-interval-ms"
LOCK_HEARTBEAT_INTERVAL_MS_DEFAULT = 3_000
LOCK_HEARTBEAT_TIMEOUT_MS = "lock.heartbeat-timeout-ms"
LOCK_HEARTBEAT_TIMEOUT_MS_DEFAULT = 15_000
LOCK_HEARTBEAT_THREADS = "lock.heartbeat-threads"
LOCK_HEARTBEAT_THREADS_DEFAULT = 4


def _parse_int(properties: t.Mapping[str, t.Any], key: str, default: int) -> int:
    raw = properties.get(key)
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default
    if isinstance(raw, bool):
        raise ValueError(f"Expected integer for {key}, got boolean {raw!r}")
    return int(str(raw).strip())


class LockManager(ABC):
    """Abstract lock manager used to coordinate atomic Hadoop metadata commits."""

    @abstractmethod
    def initialize(self, properties: t.Mapping[str, t.Any]) -> None:
        """Initialize the lock manager from catalog properties."""

    @abstractmethod
    def acquire(self, entity_id: str, owner_id: str) -> bool:
        """Acquire a lock on ``entity_id`` for ``owner_id``."""

    @abstractmethod
    def release(self, entity_id: str, owner_id: str) -> bool:
        """Release a lock on ``entity_id`` held by ``owner_id``."""

    def close(self) -> None:
        """Release resources held by this lock manager."""


class BaseLockManager(LockManager, ABC):
    """Base class parsing Iceberg's standard ``lock.*`` timeout and heartbeat settings."""

    acquire_timeout_ms: int = LOCK_ACQUIRE_TIMEOUT_MS_DEFAULT
    acquire_interval_ms: int = LOCK_ACQUIRE_INTERVAL_MS_DEFAULT
    heartbeat_interval_ms: int = LOCK_HEARTBEAT_INTERVAL_MS_DEFAULT
    heartbeat_timeout_ms: int = LOCK_HEARTBEAT_TIMEOUT_MS_DEFAULT
    heartbeat_threads: int = LOCK_HEARTBEAT_THREADS_DEFAULT

    def initialize(self, properties: t.Mapping[str, t.Any]) -> None:
        self.acquire_timeout_ms = _parse_int(
            properties, LOCK_ACQUIRE_TIMEOUT_MS, LOCK_ACQUIRE_TIMEOUT_MS_DEFAULT
        )
        self.acquire_interval_ms = _parse_int(
            properties, LOCK_ACQUIRE_INTERVAL_MS, LOCK_ACQUIRE_INTERVAL_MS_DEFAULT
        )
        self.heartbeat_interval_ms = _parse_int(
            properties, LOCK_HEARTBEAT_INTERVAL_MS, LOCK_HEARTBEAT_INTERVAL_MS_DEFAULT
        )
        self.heartbeat_timeout_ms = _parse_int(
            properties, LOCK_HEARTBEAT_TIMEOUT_MS, LOCK_HEARTBEAT_TIMEOUT_MS_DEFAULT
        )
        self.heartbeat_threads = _parse_int(
            properties, LOCK_HEARTBEAT_THREADS, LOCK_HEARTBEAT_THREADS_DEFAULT
        )


@dataclass
class _InMemoryLockEntry:
    owner_id: str
    expire_at: float


class InMemoryLockManager(BaseLockManager):
    """In-process thread-safe lock manager with per-instance safe teardown.

    Coordinates concurrent commits across ``HadoopCatalog`` instances in the same
    process using a shared lock table, while ``close()`` only releases locks and
    cancels heartbeat timers owned by that manager instance.
    """

    _LOCKS_GUARD = threading.Lock()
    _LOCKS: dict[str, _InMemoryLockEntry] = {}

    def __init__(self, properties: t.Mapping[str, t.Any] | None = None) -> None:
        self._instance_guard = threading.Lock()
        self._closed = False
        self._owned_locks: set[tuple[str, str]] = set()
        self._heartbeat_stops: dict[tuple[str, str], threading.Event] = {}
        self.initialize(properties or {})

    def _start_heartbeat(self, entity_id: str, owner_id: str) -> None:
        key = (entity_id, owner_id)
        stop_event = threading.Event()
        interval_s = max(0.05, self.heartbeat_interval_ms / 1000.0)
        timeout_s = max(0.1, self.heartbeat_timeout_ms / 1000.0)

        def _beat() -> None:
            while not stop_event.wait(interval_s):
                lost = False
                with self._LOCKS_GUARD:
                    current = self._LOCKS.get(entity_id)
                    if current is None or current.owner_id != owner_id:
                        lost = True
                    else:
                        current.expire_at = time.monotonic() + timeout_s
                if lost:
                    with self._instance_guard:
                        if self._heartbeat_stops.get(key) is stop_event:
                            self._heartbeat_stops.pop(key, None)
                            self._owned_locks.discard(key)
                    return

        thread = threading.Thread(
            target=_beat,
            name=f"iceberg-lock-hb-{hash(key) & 0xFFFF:04x}",
            daemon=True,
        )
        with self._instance_guard:
            if self._closed or key not in self._owned_locks:
                if self._closed:
                    with self._LOCKS_GUARD:
                        current = self._LOCKS.get(entity_id)
                        if current is not None and current.owner_id == owner_id:
                            self._LOCKS.pop(entity_id, None)
                return
            prev_stop = self._heartbeat_stops.pop(key, None)
            if prev_stop is not None:
                prev_stop.set()
            self._heartbeat_stops[key] = stop_event
        thread.start()

    def _stop_heartbeat(self, entity_id: str, owner_id: str) -> None:
        key = (entity_id, owner_id)
        with self._instance_guard:
            stop_event = self._heartbeat_stops.pop(key, None)
            self._owned_locks.discard(key)
        if stop_event is not None:
            stop_event.set()

    def acquire_once(self, entity_id: str, owner_id: str) -> None:
        now = time.monotonic()
        timeout_s = max(0.1, self.heartbeat_timeout_ms / 1000.0)
        key = (entity_id, owner_id)
        with self._instance_guard:
            if self._closed:
                raise RuntimeError("LockManager is closed")
            with self._LOCKS_GUARD:
                current = self._LOCKS.get(entity_id)
                if current is not None and current.expire_at > now:
                    raise RuntimeError(
                        f"Lock for {entity_id} currently held by {current.owner_id}, "
                        f"expiration: {current.expire_at}"
                    )
                self._LOCKS[entity_id] = _InMemoryLockEntry(owner_id=owner_id, expire_at=now + timeout_s)
            self._owned_locks.add(key)
        self._start_heartbeat(entity_id, owner_id)

    def acquire(self, entity_id: str, owner_id: str) -> bool:
        deadline = time.monotonic() + max(0.0, self.acquire_timeout_ms / 1000.0)
        interval_s = max(0.005, self.acquire_interval_ms / 1000.0)
        while True:
            with self._instance_guard:
                if self._closed:
                    return False
            try:
                self.acquire_once(entity_id, owner_id)
                return True
            except RuntimeError:
                with self._instance_guard:
                    if self._closed:
                        return False
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                time.sleep(min(interval_s, remaining))

    def release(self, entity_id: str, owner_id: str) -> bool:
        released = False
        with self._LOCKS_GUARD:
            current = self._LOCKS.get(entity_id)
            if current is None:
                logger.error("Cannot find lock for entity %s", entity_id)
            elif current.owner_id != owner_id:
                logger.error(
                    "Cannot unlock %s by %s, current owner: %s",
                    entity_id,
                    owner_id,
                    current.owner_id,
                )
            else:
                self._LOCKS.pop(entity_id, None)
                released = True
        self._stop_heartbeat(entity_id, owner_id)
        return released

    def close(self) -> None:
        with self._instance_guard:
            self._closed = True
            owned = list(self._owned_locks)
            stops = list(self._heartbeat_stops.values())
            self._owned_locks.clear()
            self._heartbeat_stops.clear()
        for stop_event in stops:
            stop_event.set()
        if owned:
            with self._LOCKS_GUARD:
                for entity_id, owner_id in owned:
                    current = self._LOCKS.get(entity_id)
                    if current is not None and current.owner_id == owner_id:
                        self._LOCKS.pop(entity_id, None)


def _strip_optional(value: t.Any) -> str:
    return str(value).strip() if value is not None else ""


def load_lock_manager(properties: t.Mapping[str, t.Any]) -> LockManager:
    """Load custom ``LockManager`` from ``py-lock-impl`` / ``lock-impl``, else in-memory default."""
    impl_str = _strip_optional(properties.get(PY_LOCK_IMPL)) or _strip_optional(properties.get(LOCK_IMPL))
    if not impl_str:
        return InMemoryLockManager(properties)
    if "." not in impl_str:
        raise ValueError(f"LockManager implementation must be 'module.ClassName', got: {impl_str}")

    module_name, class_name = impl_str.rsplit(".", 1)
    try:
        module = importlib.import_module(module_name)
        cls = getattr(module, class_name)
    except Exception as exc:
        raise ValueError(f"Cannot initialize LockManager implementation {impl_str}: {exc}") from exc

    if not isinstance(cls, type) or not issubclass(cls, LockManager):
        raise ValueError(f"Cannot initialize LockManager, {impl_str} does not implement LockManager.")
    if inspect.isabstract(cls):
        raise ValueError(f"Cannot initialize abstract LockManager class: {impl_str}")

    try:
        manager = cls()
    except Exception as exc:
        raise ValueError(f"Cannot initialize LockManager implementation {impl_str}: {exc}") from exc
    manager.initialize(properties)
    return manager
