from __future__ import annotations

import logging
import os
import socket
import threading
import typing as t
from datetime import datetime, timedelta, timezone

from kubernetes import client
from kubernetes.client.rest import ApiException

logger = logging.getLogger(__name__)


class K8sLeaseElector:
    """
    Lightweight leader election backed by a Kubernetes coordination.k8s.io/v1 Lease.

    Ensures only one API Pod (or Gunicorn worker) runs global reconciliation routines at a time.
    """

    def __init__(
        self,
        namespace: str,
        lease_name: str,
        lease_duration_seconds: int = 90,
        holder_identity: t.Optional[str] = None,
        coordination_api: t.Optional[client.CoordinationV1Api] = None,
    ) -> None:
        self.namespace = namespace
        self.lease_name = lease_name
        self.lease_duration_seconds = max(int(lease_duration_seconds), 1)
        self.holder_identity = holder_identity or f"{os.getenv('POD_NAME') or socket.gethostname()}-pid{os.getpid()}"
        self.coordination_api = coordination_api or client.CoordinationV1Api()
        self._is_leader: bool = False
        self._lock = threading.Lock()

    @property
    def is_leader(self) -> bool:
        """Returns whether this elector currently holds the Lease."""
        return self._is_leader

    @staticmethod
    def _as_utc(dt: t.Optional[datetime]) -> t.Optional[datetime]:
        if dt is None:
            return None
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)

    @staticmethod
    def _ensure_microseconds(dt: datetime) -> datetime:
        return dt.replace(microsecond=1) if dt.microsecond == 0 else dt

    def try_acquire_or_renew(self) -> bool:
        """
        Attempts to acquire or renew the Kubernetes Lease using optimistic concurrency.
        Returns True if this instance is currently the active leader.
        """
        with self._lock:
            now = self._ensure_microseconds(datetime.now(timezone.utc))
            try:
                lease = self.coordination_api.read_namespaced_lease(
                    name=self.lease_name,
                    namespace=self.namespace,
                )
            except ApiException as e:
                if e.status == 404:
                    return self._create_lease(now)
                logger.warning(f"Failed to read Lease '{self.lease_name}' in '{self.namespace}': {e.reason}")
                self._is_leader = False
                return False
            except Exception as e:
                logger.warning(f"Unexpected error reading Lease '{self.lease_name}': {e}")
                self._is_leader = False
                return False

            spec = lease.spec
            holder = spec.holder_identity if spec else None
            duration = (
                spec.lease_duration_seconds
                if (spec and spec.lease_duration_seconds)
                else self.lease_duration_seconds
            )

            if holder == self.holder_identity:
                if isinstance(lease.spec.acquire_time, datetime):
                    lease.spec.acquire_time = self._ensure_microseconds(lease.spec.acquire_time)
                lease.spec.renew_time = now
                lease.spec.lease_duration_seconds = self.lease_duration_seconds
                try:
                    self.coordination_api.replace_namespaced_lease(
                        name=self.lease_name,
                        namespace=self.namespace,
                        body=lease,
                    )
                    self._is_leader = True
                    return True
                except ApiException as e:
                    if e.status == 409:
                        logger.info(f"Lost Lease '{self.lease_name}' renewal race (409 Conflict).")
                    else:
                        logger.warning(f"Failed to renew Lease '{self.lease_name}': {e.reason}")
                    self._is_leader = False
                    return False
                except Exception as e:
                    logger.warning(f"Unexpected error renewing Lease '{self.lease_name}': {e}")
                    self._is_leader = False
                    return False

            renew_utc = self._as_utc(spec.renew_time if spec else None)
            is_expired = (
                (not holder)
                or (renew_utc is None)
                or (now > renew_utc + timedelta(seconds=duration))
            )
            if not is_expired:
                self._is_leader = False
                return False

            if lease.spec is None:
                lease.spec = client.V1LeaseSpec()
            lease.spec.holder_identity = self.holder_identity
            lease.spec.acquire_time = now
            lease.spec.renew_time = now
            lease.spec.lease_duration_seconds = self.lease_duration_seconds
            lease.spec.lease_transitions = (lease.spec.lease_transitions or 0) + 1

            try:
                self.coordination_api.replace_namespaced_lease(
                    name=self.lease_name,
                    namespace=self.namespace,
                    body=lease,
                )
                self._is_leader = True
                logger.info(f"Acquired Lease '{self.lease_name}' as '{self.holder_identity}'.")
                return True
            except ApiException as e:
                if e.status == 409:
                    logger.debug(f"Another replica won Lease '{self.lease_name}' takeover race.")
                else:
                    logger.warning(f"Failed to acquire Lease '{self.lease_name}': {e.reason}")
                self._is_leader = False
                return False
            except Exception as e:
                logger.warning(f"Unexpected error acquiring Lease '{self.lease_name}': {e}")
                self._is_leader = False
                return False

    def _create_lease(self, now: datetime) -> bool:
        lease = client.V1Lease(
            metadata=client.V1ObjectMeta(name=self.lease_name, namespace=self.namespace),
            spec=client.V1LeaseSpec(
                holder_identity=self.holder_identity,
                lease_duration_seconds=self.lease_duration_seconds,
                acquire_time=now,
                renew_time=now,
                lease_transitions=0,
            ),
        )
        try:
            self.coordination_api.create_namespaced_lease(namespace=self.namespace, body=lease)
            self._is_leader = True
            logger.info(f"Created and acquired Lease '{self.lease_name}' as '{self.holder_identity}'.")
            return True
        except ApiException as e:
            if e.status == 409:
                logger.debug(f"Another replica created Lease '{self.lease_name}' concurrently.")
            else:
                logger.warning(f"Failed to create Lease '{self.lease_name}': {e.reason}")
            self._is_leader = False
            return False
        except Exception as e:
            logger.warning(f"Unexpected error creating Lease '{self.lease_name}': {e}")
            self._is_leader = False
            return False

    def release(self) -> None:
        """Releases the Lease on graceful shutdown if this instance is the current holder."""
        with self._lock:
            if not self._is_leader:
                return
            try:
                lease = self.coordination_api.read_namespaced_lease(
                    name=self.lease_name,
                    namespace=self.namespace,
                )
                if lease.spec and lease.spec.holder_identity == self.holder_identity:
                    if isinstance(lease.spec.acquire_time, datetime):
                        lease.spec.acquire_time = self._ensure_microseconds(lease.spec.acquire_time)
                    lease.spec.holder_identity = ""
                    lease.spec.renew_time = self._ensure_microseconds(datetime.now(timezone.utc))
                    self.coordination_api.replace_namespaced_lease(
                        name=self.lease_name,
                        namespace=self.namespace,
                        body=lease,
                    )
                    logger.info(f"Released Lease '{self.lease_name}' held by '{self.holder_identity}'.")
            except Exception as e:
                logger.debug(f"Ignored error releasing Lease '{self.lease_name}': {e}")
            finally:
                self._is_leader = False
