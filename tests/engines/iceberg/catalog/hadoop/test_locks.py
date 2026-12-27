"""Unit tests for ``LockManager`` and ``InMemoryLockManager``."""

from __future__ import annotations

import threading
import unittest
import uuid

from engines.iceberg.catalog.hadoop import (
    InMemoryLockManager,
    LockManager,
    load_lock_manager,
)


class _DummyLock(LockManager):
    def initialize(self, properties) -> None:
        pass

    def acquire(self, entity_id: str, owner_id: str) -> bool:
        return True

    def release(self, entity_id: str, owner_id: str) -> bool:
        return True


class TestLockManager(unittest.TestCase):

    def test_load_lock_manager_whitespace_py_lock_impl_falls_back_to_lock_impl(self):
        """Bug 9: whitespace-only py-lock-impl shadows a valid lock-impl."""
        impl = f"{_DummyLock.__module__}.{_DummyLock.__qualname__}"
        lm = load_lock_manager({"py-lock-impl": "   ", "lock-impl": impl})
        self.assertIsInstance(lm, _DummyLock)

    def test_in_memory_lock_manager_stale_owner_release_cleans_up_heartbeat_state(self):
        """Bug: release() by an expired/stale owner leaks _owned_locks and _heartbeat_stops entries."""
        import time

        lm = InMemoryLockManager({"lock.heartbeat-timeout-ms": "100", "lock.heartbeat-interval-ms": "5000"})
        try:
            self.assertTrue(lm.acquire("ent_exp", "owner1"))
            time.sleep(0.15)
            self.assertTrue(lm.acquire("ent_exp", "owner2"))
            released = lm.release("ent_exp", "owner1")
            self.assertFalse(released)
            self.assertNotIn(("ent_exp", "owner1"), lm._owned_locks)
            self.assertNotIn(("ent_exp", "owner1"), lm._heartbeat_stops)
        finally:
            lm.close()

    def test_in_memory_lock_manager_heartbeat_cleans_up_state_after_lock_expiry_takeover(self):
        """Bug: _beat() returns on expiry takeover without removing entry from _owned_locks / _heartbeat_stops."""
        import time

        lm1 = InMemoryLockManager({"lock.heartbeat-timeout-ms": "100", "lock.heartbeat-interval-ms": "50"})
        lm2 = InMemoryLockManager({"lock.heartbeat-timeout-ms": "100", "lock.heartbeat-interval-ms": "5000"})
        try:
            self.assertTrue(lm1.acquire("ent_hb_leak", "owner1"))
            with InMemoryLockManager._LOCKS_GUARD:
                InMemoryLockManager._LOCKS["ent_hb_leak"].expire_at = time.monotonic() - 1.0
            self.assertTrue(lm2.acquire("ent_hb_leak", "owner2"))
            time.sleep(0.15)
            self.assertNotIn(("ent_hb_leak", "owner1"), lm1._owned_locks)
            self.assertNotIn(("ent_hb_leak", "owner1"), lm1._heartbeat_stops)
        finally:
            lm1.close()
            lm2.close()

    def test_load_lock_manager_rejects_abstract_lock_manager_with_value_error(self):
        """Bug: load_lock_manager raises raw TypeError instead of ValueError for abstract LockManager classes."""
        with self.assertRaises(ValueError):
            load_lock_manager({"py-lock-impl": "engines.iceberg.catalog.hadoop.locks.LockManager"})

    def test_in_memory_lock_manager_close_race_must_not_leak_lock_or_heartbeat(self):
        """Bug: close() racing between _LOCKS insertion and _start_heartbeat leaks the lock and heartbeat."""
        mgr = InMemoryLockManager({"lock.heartbeat-interval-ms": "50", "lock.heartbeat-timeout-ms": "500"})
        entity_id = f"race-close-{uuid.uuid4().hex[:8]}"
        owner_id = "owner1"
        entered = threading.Event()
        proceed = threading.Event()
        orig_start = mgr._start_heartbeat

        def _slow_start(e: str, o: str) -> None:
            entered.set()
            proceed.wait(2.0)
            return orig_start(e, o)

        mgr._start_heartbeat = _slow_start  # type: ignore[method-assign]
        worker = threading.Thread(target=lambda: mgr.acquire_once(entity_id, owner_id))
        try:
            worker.start()
            self.assertTrue(entered.wait(2.0))
            mgr.close()
            proceed.set()
            worker.join(2.0)
            self.assertNotIn(entity_id, InMemoryLockManager._LOCKS)
        finally:
            proceed.set()
            worker.join(2.0)
            mgr.release(entity_id, owner_id)


if __name__ == "__main__":
    unittest.main()
