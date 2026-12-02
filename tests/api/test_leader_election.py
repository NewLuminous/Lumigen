import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import unittest
from unittest.mock import MagicMock

from kubernetes import client
from kubernetes.client.rest import ApiException

from api.integrations.kubernetes.leader_election import K8sLeaseElector
from api.services.reconciler import JobReconciler


class _InMemoryLeaseApi:
    """Thread-safe fake CoordinationV1Api simulating optimistic resourceVersion concurrency."""

    def __init__(self) -> None:
        self.lease: client.V1Lease = None
        self.version: int = 0

    def read_namespaced_lease(self, name: str, namespace: str) -> client.V1Lease:
        if self.lease is None:
            raise ApiException(status=404, reason="Not Found")
        return client.V1Lease(
            metadata=client.V1ObjectMeta(
                name=self.lease.metadata.name,
                namespace=self.lease.metadata.namespace,
                resource_version=self.lease.metadata.resource_version,
            ),
            spec=client.V1LeaseSpec(
                holder_identity=self.lease.spec.holder_identity,
                lease_duration_seconds=self.lease.spec.lease_duration_seconds,
                acquire_time=self.lease.spec.acquire_time,
                renew_time=self.lease.spec.renew_time,
                lease_transitions=self.lease.spec.lease_transitions,
            ),
        )

    def create_namespaced_lease(self, namespace: str, body: client.V1Lease) -> client.V1Lease:
        if self.lease is not None:
            raise ApiException(status=409, reason="AlreadyExists")
        self.version += 1
        body.metadata.resource_version = str(self.version)
        self.lease = body
        return body

    def replace_namespaced_lease(self, name: str, namespace: str, body: client.V1Lease) -> client.V1Lease:
        if self.lease is None:
            raise ApiException(status=404, reason="Not Found")
        if body.metadata.resource_version != self.lease.metadata.resource_version:
            raise ApiException(status=409, reason="Conflict")
        self.version += 1
        body.metadata.resource_version = str(self.version)
        self.lease = body
        return body


class TestK8sLeaseElector(unittest.TestCase):
    def test_single_replica_acquires_and_second_replica_stands_by(self):
        fake_api = _InMemoryLeaseApi()
        pod1 = K8sLeaseElector("lumigen", "lumigen-reconciler-leader", 90, holder_identity="pod-1", coordination_api=fake_api)
        pod2 = K8sLeaseElector("lumigen", "lumigen-reconciler-leader", 90, holder_identity="pod-2", coordination_api=fake_api)

        self.assertTrue(pod1.try_acquire_or_renew())
        self.assertTrue(pod1.is_leader)
        self.assertFalse(pod2.try_acquire_or_renew())
        self.assertFalse(pod2.is_leader)
        # Leader renews cleanly
        self.assertTrue(pod1.try_acquire_or_renew())
        self.assertTrue(pod1.is_leader)

    def test_409_conflict_during_simultaneous_takeover(self):
        mock_api = MagicMock()
        expired_time = datetime.now(timezone.utc) - timedelta(seconds=200)
        stale_lease = client.V1Lease(
            metadata=client.V1ObjectMeta(name="lumigen-reconciler-leader", namespace="lumigen", resource_version="5"),
            spec=client.V1LeaseSpec(
                holder_identity="dead-pod",
                lease_duration_seconds=90,
                acquire_time=expired_time,
                renew_time=expired_time,
                lease_transitions=0,
            ),
        )
        mock_api.read_namespaced_lease.return_value = stale_lease
        mock_api.replace_namespaced_lease.side_effect = ApiException(status=409, reason="Conflict")

        elector = K8sLeaseElector("lumigen", "lumigen-reconciler-leader", 90, holder_identity="pod-2", coordination_api=mock_api)
        self.assertFalse(elector.try_acquire_or_renew())
        self.assertFalse(elector.is_leader)

    def test_expired_lease_takeover_and_graceful_release(self):
        fake_api = _InMemoryLeaseApi()
        pod1 = K8sLeaseElector("lumigen", "lumigen-reconciler-leader", 90, holder_identity="pod-1", coordination_api=fake_api)
        pod2 = K8sLeaseElector("lumigen", "lumigen-reconciler-leader", 90, holder_identity="pod-2", coordination_api=fake_api)

        self.assertTrue(pod1.try_acquire_or_renew())
        pod1.release()
        self.assertFalse(pod1.is_leader)

        # Pod 2 can take over immediately after graceful release
        self.assertTrue(pod2.try_acquire_or_renew())
        self.assertTrue(pod2.is_leader)

        # Force expiry on Pod 2's lease so Pod 1 can take over
        fake_api.lease.spec.renew_time = datetime.now(timezone.utc) - timedelta(seconds=120)
        self.assertTrue(pod1.try_acquire_or_renew())
        self.assertTrue(pod1.is_leader)
        self.assertEqual(fake_api.lease.spec.lease_transitions, 2)

    def test_ensure_microseconds_avoids_zero_microsecond_k8s_rejection(self):
        zero_us = datetime(2026, 1, 1, 12, 0, 0, microsecond=0, tzinfo=timezone.utc)
        fixed = K8sLeaseElector._ensure_microseconds(zero_us)
        self.assertEqual(fixed.microsecond, 1)
        non_zero = datetime(2026, 1, 1, 12, 0, 0, microsecond=500, tzinfo=timezone.utc)
        self.assertEqual(K8sLeaseElector._ensure_microseconds(non_zero).microsecond, 500)


class TestJobReconcilerLeadership(unittest.IsolatedAsyncioTestCase):
    async def test_reconciler_skips_when_standby_and_releases_on_stop(self):
        elector = MagicMock()
        calls = {"n": 0}

        def _leader_seq():
            calls["n"] += 1
            return calls["n"] > 1

        elector.try_acquire_or_renew.side_effect = _leader_seq
        job_manager = MagicMock()
        executor = ThreadPoolExecutor(max_workers=2)
        reconciler = JobReconciler(interval_seconds=0.01, leader_elector=elector)

        try:
            reconciler.start(job_manager, executor)
            await asyncio.sleep(0.06)
            await reconciler.stop()
        finally:
            executor.shutdown(wait=True)

        self.assertGreaterEqual(elector.try_acquire_or_renew.call_count, 2)
        self.assertGreaterEqual(job_manager.auto_heal_routine.call_count, 1)
        self.assertLess(job_manager.auto_heal_routine.call_count, elector.try_acquire_or_renew.call_count)
        elector.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
