from datetime import datetime, timezone
import unittest
from unittest.mock import MagicMock, patch

from kubernetes import client
from kubernetes.client.rest import ApiException

from core.config.root import Config
from api.enums import JobStatus
from api.integrations.kubernetes.adapter import KubernetesAdapter


def _build_mocked_k8s_adapter() -> KubernetesAdapter:
    with patch("api.integrations.kubernetes.adapter.config.load_incluster_config"), \
         patch("api.integrations.kubernetes.adapter.client.CoreV1Api") as mock_core_cls, \
         patch("api.integrations.kubernetes.adapter.client.BatchV1Api") as mock_batch_cls, \
         patch("api.integrations.kubernetes.adapter.CustomObjectsApi"):
        mock_core = MagicMock()
        mock_batch = MagicMock()
        mock_core_cls.return_value = mock_core
        mock_batch_cls.return_value = mock_batch
        adapter = KubernetesAdapter(namespace="lumigen")
    return adapter


def _minimal_config() -> Config:
    return Config(
        source={"type": "fake", "num_row": 1, "schema_type": [{"name": "id", "fake_type": "unix_time"}]},
        sink={"type": "console"},
        job_properties={"source_table": "src", "sink_table": "dst"},
    )


class TestKubernetesAdapterConcurrency(unittest.TestCase):
    def test_namespace_create_409_ignored_on_concurrent_startup(self):
        with patch("api.integrations.kubernetes.adapter.config.load_incluster_config"), \
             patch("api.integrations.kubernetes.adapter.client.CoreV1Api") as mock_core_cls, \
             patch("api.integrations.kubernetes.adapter.client.BatchV1Api"), \
             patch("api.integrations.kubernetes.adapter.CustomObjectsApi"):
            mock_core = MagicMock()
            mock_core.read_namespace.side_effect = ApiException(status=404, reason="Not Found")
            mock_core.create_namespace.side_effect = ApiException(status=409, reason="AlreadyExists")
            mock_core_cls.return_value = mock_core

            adapter = KubernetesAdapter(namespace="lumigen")
            self.assertEqual(adapter.namespace, "lumigen")

    def test_submit_skips_when_existing_job_is_created_or_failing(self):
        adapter = _build_mocked_k8s_adapter()
        cfg = _minimal_config()

        for non_end_status_job, expected_status in [
            (
                client.V1Job(
                    metadata=client.V1ObjectMeta(name="etl-job-1", uid="uid-1"),
                    status=client.V1JobStatus(),  # maps to JobStatus.CREATED
                ),
                JobStatus.CREATED,
            ),
            (
                client.V1Job(
                    metadata=client.V1ObjectMeta(name="etl-job-1", uid="uid-2"),
                    status=client.V1JobStatus(failed=1),  # maps to JobStatus.FAILING
                ),
                JobStatus.FAILING,
            ),
        ]:
            adapter.batch_v1_api.reset_mock()
            adapter.batch_v1_api.list_namespaced_job.return_value = client.V1JobList(items=[non_end_status_job])
            res = adapter.submit_job(cfg, id="job-1", name="etl")
            self.assertEqual(res.status, expected_status)
            adapter.batch_v1_api.delete_namespaced_job.assert_not_called()
            adapter.batch_v1_api.create_namespaced_job.assert_not_called()

    def test_submit_returns_pending_on_409_during_preconditioned_delete(self):
        adapter = _build_mocked_k8s_adapter()
        cfg = _minimal_config()

        failed_job = client.V1Job(
            metadata=client.V1ObjectMeta(name="etl-job-1", uid="old-uid"),
            status=client.V1JobStatus(
                conditions=[
                    client.V1JobCondition(
                        type="Failed",
                        status="True",
                        last_transition_time=datetime.now(timezone.utc),
                    )
                ]
            ),
        )
        adapter.batch_v1_api.list_namespaced_job.return_value = client.V1JobList(items=[failed_job])
        adapter.batch_v1_api.delete_namespaced_job.side_effect = ApiException(status=409, reason="Conflict")

        res = adapter.submit_job(cfg, id="job-1", name="etl")
        self.assertEqual(res.status, JobStatus.PENDING)
        delete_kwargs = adapter.batch_v1_api.delete_namespaced_job.call_args.kwargs
        self.assertEqual(delete_kwargs["body"].preconditions.uid, "old-uid")
        adapter.batch_v1_api.create_namespaced_job.assert_not_called()
        adapter.core_v1_api.delete_namespaced_secret.assert_not_called()

    def test_submit_aborts_if_secret_is_owned_by_live_job(self):
        adapter = _build_mocked_k8s_adapter()
        cfg = _minimal_config()

        adapter.batch_v1_api.list_namespaced_job.return_value = client.V1JobList(items=[])
        live_secret = client.V1Secret(
            metadata=client.V1ObjectMeta(
                name="etl-job-1",
                uid="sec-uid-1",
                owner_references=[
                    client.V1OwnerReference(
                        api_version="batch/v1",
                        kind="Job",
                        name="etl-job-1",
                        uid="active-job-uid",
                    )
                ],
            )
        )
        adapter.core_v1_api.read_namespaced_secret.return_value = live_secret
        adapter.batch_v1_api.read_namespaced_job.return_value = client.V1Job(
            metadata=client.V1ObjectMeta(name="etl-job-1", uid="active-job-uid")
        )

        res = adapter.submit_job(cfg, id="job-1", name="etl")
        self.assertEqual(res.status, JobStatus.PENDING)
        adapter.core_v1_api.delete_namespaced_secret.assert_not_called()
        adapter.batch_v1_api.create_namespaced_job.assert_not_called()

    def test_get_batch_job_info_uses_targeted_selector_and_batched_pod_errors(self):
        adapter = _build_mocked_k8s_adapter()

        pending_job = client.V1Job(
            metadata=client.V1ObjectMeta(
                name="etl-job-a",
                labels={
                    "lumigen/job-id": "job-a",
                    "lumigen/job-name": "etl",
                },
            ),
            status=client.V1JobStatus(active=1, ready=0),
        )
        adapter.batch_v1_api.list_namespaced_job.return_value = client.V1JobList(items=[pending_job])
        adapter.core_v1_api.list_namespaced_pod.return_value = client.V1PodList(
            items=[
                client.V1Pod(
                    metadata=client.V1ObjectMeta(
                        name="etl-job-a-xyz",
                        labels={"job-name": "etl-job-a"},
                        creation_timestamp=datetime.now(timezone.utc),
                    ),
                    status=client.V1PodStatus(
                        container_statuses=[
                            client.V1ContainerStatus(
                                name="etl-container",
                                image="bad/image:latest",
                                image_id="",
                                ready=False,
                                restart_count=0,
                                state=client.V1ContainerState(
                                    waiting=client.V1ContainerStateWaiting(
                                        reason="ImagePullBackOff",
                                        message="Back-off pulling image",
                                    )
                                ),
                            )
                        ]
                    ),
                )
            ]
        )

        batch = adapter.get_batch_job_info(["job-a", "job-b"])
        job_selector = adapter.batch_v1_api.list_namespaced_job.call_args.kwargs["label_selector"]
        self.assertEqual(job_selector, "app.kubernetes.io/managed-by=lumigen,lumigen/job-id in (job-a,job-b)")
        pod_selector = adapter.core_v1_api.list_namespaced_pod.call_args.kwargs["label_selector"]
        self.assertEqual(pod_selector, "job-name in (etl-job-a)")

        self.assertEqual(batch["job-a"].status, JobStatus.FAILED)
        self.assertIn("ImagePullBackOff", batch["job-a"].message)
        self.assertEqual(batch["job-b"].status, JobStatus.UNKNOWABLE)

    def test_delete_k8s_job_by_name_stops_if_uid_changes_during_poll(self):
        adapter = _build_mocked_k8s_adapter()
        adapter.batch_v1_api.read_namespaced_job.return_value = client.V1Job(
            metadata=client.V1ObjectMeta(name="etl-job-1", uid="newer-uid")
        )
        with patch("api.integrations.kubernetes.adapter.time.sleep"):
            deleted = adapter._delete_k8s_job_by_name("etl-job-1", uid="old-uid", wait_for_deletion=True)
        self.assertFalse(deleted)

    def test_auto_heal_job_routes_through_submit_job_and_prune_passes_uid(self):
        import base64
        import json
        from utils import yaml

        adapter = _build_mocked_k8s_adapter()
        cfg = _minimal_config()
        encoded_cfg = base64.b64encode(yaml.dump(json.loads(cfg.json())).encode("utf-8")).decode("utf-8")

        failed_streaming = client.V1Job(
            metadata=client.V1ObjectMeta(
                name="etl-job-1",
                uid="failed-uid-1",
                creation_timestamp=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
                labels={
                    "lumigen/job-id": "job-1",
                    "lumigen/job-name": "etl",
                    "lumigen/job-mode": "streaming",
                },
            ),
            status=client.V1JobStatus(
                start_time=datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc),
                completion_time=datetime(2026, 1, 1, 2, 0, 0, tzinfo=timezone.utc),
                conditions=[
                    client.V1JobCondition(
                        type="Failed",
                        status="True",
                        last_transition_time=datetime(2026, 1, 1, 2, 0, 0, tzinfo=timezone.utc),
                    )
                ],
            ),
        )
        adapter.batch_v1_api.list_namespaced_job.return_value = client.V1JobList(items=[failed_streaming])
        adapter.core_v1_api.read_namespaced_secret.return_value = client.V1Secret(data={"config.yaml": encoded_cfg})

        with patch.object(adapter, "submit_job", return_value=MagicMock()) as mock_submit:
            healed = adapter.auto_heal_job("job-1")
            self.assertTrue(healed)
            mock_submit.assert_called_once()

        # Verify _prune_jobs deletes with the job's UID precondition
        failed_jobs = [
            client.V1Job(
                metadata=client.V1ObjectMeta(
                    name=f"etl-job-{i}",
                    uid=f"uid-{i}",
                    creation_timestamp=datetime(2026, 1, 1, 0, i, 0, tzinfo=timezone.utc),
                    labels={"lumigen/job-id": f"job-{i}", "lumigen/job-name": "etl"},
                ),
                status=client.V1JobStatus(
                    conditions=[
                        client.V1JobCondition(
                            type="Failed",
                            status="True",
                            last_transition_time=datetime(2026, 1, 1, 0, i + 1, 0, tzinfo=timezone.utc),
                        )
                    ]
                ),
            )
            for i in range(5)
        ]
        adapter.batch_v1_api.list_namespaced_job.return_value = client.V1JobList(items=failed_jobs)
        adapter.batch_v1_api.delete_namespaced_job.reset_mock()
        pruned = adapter._prune_jobs()
        self.assertGreater(pruned, 0)
        for call in adapter.batch_v1_api.delete_namespaced_job.call_args_list:
            self.assertIsNotNone(call.kwargs["body"].preconditions.uid)

    def test_namespace_read_403_skips_verification_gracefully(self):
        with patch("api.integrations.kubernetes.adapter.config.load_incluster_config"), \
             patch("api.integrations.kubernetes.adapter.client.CoreV1Api") as mock_core_cls, \
             patch("api.integrations.kubernetes.adapter.client.BatchV1Api"), \
             patch("api.integrations.kubernetes.adapter.CustomObjectsApi"):
            mock_core = MagicMock()
            mock_core.read_namespace.side_effect = ApiException(status=403, reason="Forbidden")
            mock_core_cls.return_value = mock_core

            adapter = KubernetesAdapter(namespace="lumigen")
            self.assertEqual(adapter.namespace, "lumigen")
            mock_core.create_namespace.assert_not_called()

    def test_pending_image_pull_error_marks_status_failed_and_allows_resubmit(self):
        adapter = _build_mocked_k8s_adapter()
        cfg = _minimal_config()

        pending_job = client.V1Job(
            metadata=client.V1ObjectMeta(name="etl-job-1", uid="old-uid"),
            status=client.V1JobStatus(active=1, ready=0),
        )
        bad_pod = client.V1Pod(
            metadata=client.V1ObjectMeta(
                name="etl-job-1-pod",
                labels={"job-name": "etl-job-1"},
                creation_timestamp=datetime.now(timezone.utc),
            ),
            status=client.V1PodStatus(
                container_statuses=[
                    client.V1ContainerStatus(
                        name="etl-container",
                        image="bad/image:latest",
                        image_id="",
                        ready=False,
                        restart_count=0,
                        state=client.V1ContainerState(
                            waiting=client.V1ContainerStateWaiting(
                                reason="ImagePullBackOff",
                                message="Back-off pulling image",
                            )
                        ),
                    )
                ]
            ),
        )
        adapter.batch_v1_api.list_namespaced_job.return_value = client.V1JobList(items=[pending_job])
        adapter.core_v1_api.list_namespaced_pod.return_value = client.V1PodList(items=[bad_pod])

        # get_job_status should surface FAILED immediately
        self.assertEqual(adapter.get_job_status("job-1"), JobStatus.FAILED)

        # submit_job should treat stuck-PENDING job as FAILED and replace it (409 stops at delete)
        adapter.batch_v1_api.delete_namespaced_job.side_effect = ApiException(status=409, reason="Conflict")
        res = adapter.submit_job(cfg, id="job-1", name="etl")
        self.assertEqual(res.status, JobStatus.PENDING)
        adapter.batch_v1_api.delete_namespaced_job.assert_called_once()

    def test_create_container_config_error_has_transient_grace_period(self):
        from datetime import timedelta

        adapter = _build_mocked_k8s_adapter()
        pending_job = client.V1Job(
            metadata=client.V1ObjectMeta(name="etl-job-1", uid="uid-1"),
            status=client.V1JobStatus(active=1, ready=0),
        )

        def _pod_with_age(seconds_old: float) -> client.V1Pod:
            return client.V1Pod(
                metadata=client.V1ObjectMeta(
                    name="etl-job-1-pod",
                    labels={"job-name": "etl-job-1"},
                    creation_timestamp=datetime.now(timezone.utc) - timedelta(seconds=seconds_old),
                ),
                status=client.V1PodStatus(
                    container_statuses=[
                        client.V1ContainerStatus(
                            name="etl-container",
                            image="lumigen:latest",
                            image_id="",
                            ready=False,
                            restart_count=0,
                            state=client.V1ContainerState(
                                waiting=client.V1ContainerStateWaiting(
                                    reason="CreateContainerConfigError",
                                    message='secret "etl-job-1" not found',
                                )
                            ),
                        )
                    ]
                ),
            )

        adapter.batch_v1_api.list_namespaced_job.return_value = client.V1JobList(items=[pending_job])
        adapter.core_v1_api.list_namespaced_pod.return_value = client.V1PodList(items=[_pod_with_age(1.0)])
        self.assertEqual(adapter.get_job_status("job-1"), JobStatus.PENDING)

        adapter.core_v1_api.list_namespaced_pod.return_value = client.V1PodList(items=[_pod_with_age(20.0)])
        self.assertEqual(adapter.get_job_status("job-1"), JobStatus.FAILED)

    def test_list_jobs_non_sparse_prefetches_pods_in_single_query(self):
        adapter = _build_mocked_k8s_adapter()
        jobs = [
            client.V1Job(
                metadata=client.V1ObjectMeta(
                    name=f"etl-job-{i}",
                    labels={"lumigen/job-id": f"job-{i}", "lumigen/job-name": "etl"},
                ),
                status=client.V1JobStatus(active=1, ready=0),
            )
            for i in range(2)
        ]
        adapter.batch_v1_api.list_namespaced_job.return_value = client.V1JobList(items=jobs)
        adapter.core_v1_api.list_namespaced_pod.return_value = client.V1PodList(items=[])

        listed = adapter.list_jobs(sparse=False)
        self.assertEqual(len(listed), 2)
        self.assertEqual(adapter.core_v1_api.list_namespaced_pod.call_count, 1)

    def test_create_job_configurations_replaces_stale_orphaned_secret_on_409(self):
        adapter = _build_mocked_k8s_adapter()
        cfg = _minimal_config()
        owner_job = client.V1Job(
            api_version=None,
            kind=None,
            metadata=client.V1ObjectMeta(name="etl-job-1", uid="new-job-uid"),
        )
        stale_secret = client.V1Secret(
            metadata=client.V1ObjectMeta(
                name="etl-job-1",
                resource_version="42",
                owner_references=[],
            )
        )
        adapter.core_v1_api.create_namespaced_secret.side_effect = ApiException(status=409, reason="AlreadyExists")
        adapter.core_v1_api.read_namespaced_secret.return_value = stale_secret

        adapter._create_job_configurations("etl-job-1", {"lumigen/job-id": "job-1"}, cfg, owner=owner_job)
        adapter.core_v1_api.replace_namespaced_secret.assert_called_once()
        replaced_body = adapter.core_v1_api.replace_namespaced_secret.call_args.kwargs["body"]
        self.assertEqual(replaced_body.metadata.resource_version, "42")
        self.assertEqual(replaced_body.metadata.owner_references[0].uid, "new-job-uid")
        self.assertEqual(replaced_body.metadata.owner_references[0].api_version, "batch/v1")
        self.assertEqual(replaced_body.metadata.owner_references[0].kind, "Job")

        # Same-UID 409 should be idempotent (no replace call)
        adapter.core_v1_api.replace_namespaced_secret.reset_mock()
        idempotent_secret = client.V1Secret(
            metadata=client.V1ObjectMeta(
                name="etl-job-1",
                resource_version="43",
                owner_references=[
                    client.V1OwnerReference(
                        api_version="batch/v1", kind="Job", name="etl-job-1", uid="new-job-uid"
                    )
                ],
            )
        )
        adapter.core_v1_api.read_namespaced_secret.return_value = idempotent_secret
        adapter._create_job_configurations("etl-job-1", {"lumigen/job-id": "job-1"}, cfg, owner=owner_job)
        adapter.core_v1_api.replace_namespaced_secret.assert_not_called()


if __name__ == "__main__":
    unittest.main()
