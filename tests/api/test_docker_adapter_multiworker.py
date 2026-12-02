import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from docker import errors as docker_errors
from docker.models.containers import Container

from core.config.root import Config
from api.enums import JobStatus
from api.integrations.docker.adapter import DockerAdapter
from api.integrations.docker.enums import ContainerStatus
from api.integrations.docker.schemas import ContainerInfo


def _make_fake_container(name: str, cid: str = "sha-1", status: str = ContainerStatus.RUNNING, exit_code: int = 0):
    c = MagicMock(spec=Container)
    c.id = cid
    c.short_id = cid[:8]
    c.status = status
    c.attrs = {
        "Names": [f"/{name}"],
        "Created": "2026-11-30T00:00:00Z",
        "Mounts": [],
        "State": {
            "ExitCode": exit_code,
            "StartedAt": "2026-11-30T00:00:01Z",
            "FinishedAt": "2026-11-30T00:00:10Z" if status == ContainerStatus.EXITED else None,
        },
    }
    c.logs.return_value = b"hello logs\n"
    return c


class TestDockerAdapterMultiWorker(unittest.TestCase):
    def _make_adapter(self) -> DockerAdapter:
        with patch("api.integrations.docker.adapter.docker.from_env") as mock_from_env:
            mock_client = MagicMock()
            mock_client.containers.list.return_value = []
            mock_from_env.return_value = mock_client
            return DockerAdapter()

    def test_instance_state_is_isolated_per_adapter(self):
        a1 = self._make_adapter()
        a2 = self._make_adapter()
        self.assertIsNot(a1.job_dict, a2.job_dict)
        self.assertIsNot(a1.jobs_by_name, a2.jobs_by_name)
        self.assertIsNot(a1._submission_lock, a2._submission_lock)

    def test_refresh_on_miss_discovers_container_from_other_worker(self):
        adapter = self._make_adapter()
        remote_container = _make_fake_container("myjob.job1", cid="sha-remote", status=ContainerStatus.RUNNING)
        adapter.client.containers.list.return_value = [remote_container]

        self.assertEqual(adapter.get_job_status("job1"), JobStatus.RUNNING)
        info = adapter.get_job_info("job1")
        self.assertEqual(info.status, JobStatus.RUNNING)
        self.assertEqual(info.job_name, "myjob")
        self.assertEqual(adapter.get_job_logs("job1"), "hello logs\n")

        # Reset cache and verify stop_job & delete_job also discover via refresh-on-miss
        adapter.job_dict.clear()
        stop_res = adapter.stop_job("job1")
        self.assertEqual(stop_res.status, JobStatus.RUNNING)
        remote_container.stop.assert_called_once_with(timeout=10)

        adapter.job_dict.clear()
        del_res = adapter.delete_job("job1")
        self.assertEqual(del_res.status, JobStatus.UNKNOWABLE)
        remote_container.remove.assert_called_once_with(v=True, force=True)

    def test_stale_container_sha_refreshes_and_retries_once(self):
        adapter = self._make_adapter()
        stale_container = _make_fake_container("myjob.job1", cid="sha-old", status=ContainerStatus.RUNNING)
        stale_container.reload.side_effect = docker_errors.NotFound("gone")
        stale_container.logs.side_effect = docker_errors.NotFound("gone")

        fresh_container = _make_fake_container("myjob.job1", cid="sha-new", status=ContainerStatus.EXITED, exit_code=0)
        fresh_container.logs.return_value = b"fresh logs\n"

        adapter.job_dict["job1"] = ContainerInfo(object=stale_container, name="myjob.job1")
        adapter.client.containers.list.return_value = [fresh_container]

        self.assertEqual(adapter.get_job_status("job1"), JobStatus.FINISHED)
        self.assertEqual(adapter.get_job_logs("job1"), "fresh logs\n")

    def test_get_batch_job_info_refreshes_once_per_batch(self):
        adapter = self._make_adapter()
        c1 = _make_fake_container("myjob.job1", cid="sha-1")
        c2 = _make_fake_container("myjob.job2", cid="sha-2")
        adapter.client.containers.list.return_value = [c1, c2]
        adapter.client.containers.list.reset_mock()

        batch = adapter.get_batch_job_info(["job1", "job2", "missing"])
        self.assertEqual(adapter.client.containers.list.call_count, 1)
        self.assertEqual(batch["job1"].status, JobStatus.RUNNING)
        self.assertEqual(batch["job2"].status, JobStatus.RUNNING)
        self.assertEqual(batch["missing"].status, JobStatus.UNKNOWABLE)

    def test_submit_updates_jobs_by_name_as_set_and_serializes_with_flock(self):
        adapter = self._make_adapter()
        cfg = Config(
            source={"type": "fake", "num_row": 1, "schema_type": [{"name": "id", "fake_type": "unix_time"}]},
            sink={"type": "console"},
            job_properties={"source_table": "src", "sink_table": "dst"},
        )
        launched = _make_fake_container("myjob.job1", cid="sha-run")

        def _fake_run(**kwargs):
            adapter.client.containers.list.return_value = [launched]
            return launched

        adapter.client.containers.run.side_effect = _fake_run

        res = adapter.submit_job(cfg, id="job1", name="myjob")
        self.assertEqual(res.status, JobStatus.INITIALIZING)
        self.assertIsInstance(adapter.jobs_by_name["myjob"], set)
        self.assertIn("job1", adapter.jobs_by_name["myjob"])

        # Verify inter-process flock serializes concurrent critical sections
        events = []

        def _hold_lock(tag: str):
            with adapter._interprocess_submit_lock("flock-test"):
                events.append(f"enter-{tag}")
                time.sleep(0.05)
                events.append(f"exit-{tag}")

        t1 = threading.Thread(target=_hold_lock, args=("1",))
        t2 = threading.Thread(target=_hold_lock, args=("2",))
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        # No interleaving: enter-X is always immediately followed by exit-X
        self.assertEqual(events[0].split("-")[1], events[1].split("-")[1])
        self.assertEqual(events[2].split("-")[1], events[3].split("-")[1])

    def test_get_job_info_formats_integer_created_and_remove_missing_raises_not_found(self):
        adapter = self._make_adapter()
        c = _make_fake_container("myjob.job1", cid="sha-1")
        c.attrs["Created"] = 1700000000
        c.attrs["State"]["StartedAt"] = None
        c.reload.side_effect = lambda: None
        adapter.job_dict["job1"] = ContainerInfo(object=c, name="myjob.job1")
        with patch.object(adapter, "_reload_container"):
            info = adapter.get_job_info("job1")
        self.assertIsInstance(info.start_time, str)
        self.assertIn("2023-11-14", info.start_time)

        with self.assertRaises(docker_errors.NotFound):
            adapter._remove_container("does-not-exist")


if __name__ == "__main__":
    unittest.main()
