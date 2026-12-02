import asyncio
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from core.engine_context import SparkStatus
import api.main as api_main
from api.endpoints.v1 import jobs as jobs_endpoint
from api.services.embedded_spark import start_embedded_spark_session


class TestApiEndpointsAndLifespan(unittest.TestCase):
    def test_health_probes_gate_on_spark_status(self):
        fake_ctx = MagicMock()
        fake_ctx.get_spark_status.side_effect = [SparkStatus.INITIALIZING, SparkStatus.READY]
        fake_jm = MagicMock()
        fake_jm.auto_heal_routine = MagicMock()

        with patch("api.services.embedded_spark.start_embedded_spark_session"), \
             patch("api.dependencies.get_job_manager", new=AsyncMock(return_value=fake_jm)), \
             patch.object(api_main, "SQLContextManager") as mock_sql_mgr, \
             patch.object(api_main.settings, "ENABLE_RECONCILER", False), \
             patch.object(api_main.settings, "SPARK_READY_REQUIRED_FOR_READINESS", True):
            mock_sql_mgr.get_instance.return_value = fake_ctx
            with TestClient(api_main.app) as client:
                live = client.get("/health/live")
                self.assertEqual(live.status_code, 200)
                self.assertEqual(live.json(), {"status": "alive"})

                not_ready = client.get("/health/ready")
                self.assertEqual(not_ready.status_code, 503)
                self.assertEqual(not_ready.json()["spark_status"], "INITIALIZING")

                ready = client.get("/health/ready")
                self.assertEqual(ready.status_code, 200)
                self.assertEqual(ready.json()["status"], "ready")

    def test_lifespan_stops_background_services_before_executor_shutdown(self):
        order = []
        fake_watcher = MagicMock()
        fake_watcher.start = MagicMock(side_effect=lambda *a, **kw: order.append("watcher.start"))

        async def _stop_watcher():
            order.append("watcher.stop")

        fake_watcher.stop = AsyncMock(side_effect=_stop_watcher)

        fake_reconciler = MagicMock()
        fake_reconciler.start = MagicMock(side_effect=lambda *a, **kw: order.append("reconciler.start"))

        async def _stop_reconciler():
            order.append("reconciler.stop")

        fake_reconciler.stop = AsyncMock(side_effect=_stop_reconciler)

        fake_executor = MagicMock(spec=ThreadPoolExecutor)
        fake_executor.shutdown = MagicMock(side_effect=lambda wait=True: order.append("executor.shutdown"))

        fake_ctx = MagicMock()
        fake_ctx.close = MagicMock(side_effect=lambda: order.append("sqlctx.close"))
        fake_jm = MagicMock()
        fake_jm.namespace = "lumigen"

        with patch.object(api_main, "ThreadPoolExecutor", return_value=fake_executor), \
             patch("api.services.embedded_spark.start_embedded_spark_session"), \
             patch("api.dependencies.get_job_manager", new=AsyncMock(return_value=fake_jm)), \
             patch("api.services.watcher.JobStatusWatcher", return_value=fake_watcher), \
             patch("api.services.reconciler.JobReconciler", return_value=fake_reconciler), \
             patch("api.integrations.kubernetes.leader_election.K8sLeaseElector"), \
             patch.object(api_main, "shutdown_preview_executor", side_effect=lambda wait=True: order.append("preview_executor.shutdown")), \
             patch.object(api_main, "SQLContextManager") as mock_sql_mgr, \
             patch.object(api_main.settings, "JOB_MANAGER_TYPE", "kubernetes"), \
             patch.object(api_main.settings, "ENABLE_RECONCILER", True):
            mock_sql_mgr.get_instance.return_value = fake_ctx
            with TestClient(api_main.app):
                pass

        self.assertEqual(
            order,
            [
                "watcher.start",
                "reconciler.start",
                "reconciler.stop",
                "watcher.stop",
                "executor.shutdown",
                "preview_executor.shutdown",
                "sqlctx.close",
            ],
        )

    def test_embedded_spark_configures_bounds_and_deduplicates_init(self):
        fake_ctx = MagicMock()
        fake_ctx.get_spark_status.return_value = SparkStatus.UNINITIALIZED
        fake_spark = MagicMock()
        fake_ctx.get_spark_session.return_value = fake_spark

        with patch("api.services.embedded_spark.SQLContextManager.get_instance", return_value=fake_ctx), \
             patch("api.services.embedded_spark._init_thread", None), \
             patch("pyspark.conf.SparkConf") as mock_conf_cls:
            mock_conf = MagicMock()
            mock_conf_cls.return_value = mock_conf
            created_threads = []

            class _SyncThread:
                def __init__(self, target, daemon=True, name=None):
                    self._target = target
                    self._alive = False
                    created_threads.append(self)

                def start(self):
                    self._alive = True
                    self._target()
                    self._alive = False
                    fake_ctx.get_spark_status.return_value = SparkStatus.READY

                def is_alive(self):
                    return self._alive

            with patch("api.services.embedded_spark.threading.Thread", side_effect=_SyncThread):
                start_embedded_spark_session()
                start_embedded_spark_session()

            self.assertEqual(len(created_threads), 1)
            mock_conf.setMaster.assert_called_once_with("local[2]")
            mock_conf.set.assert_any_call("spark.driver.memory", "1g")
            mock_conf.set.assert_any_call("spark.ui.enabled", "false")
            mock_conf.set.assert_any_call("spark.sql.shuffle.partitions", "4")


class TestJobsRouterAsyncSafety(unittest.IsolatedAsyncioTestCase):
    async def test_sparse_list_jobs_offloads_to_executor(self):
        fake_jm = MagicMock()
        fake_jm.list_jobs.return_value = [{"job_id": "j1"}]
        executor = ThreadPoolExecutor(max_workers=1)
        loop = asyncio.get_running_loop()
        try:
            with patch.object(loop, "run_in_executor", wraps=loop.run_in_executor) as spy:
                res = await jobs_endpoint.list_jobs(sparse=True, name=None, job_manager=fake_jm, executor=executor)
                self.assertEqual(res, [{"job_id": "j1"}])
                self.assertEqual(spy.call_count, 1)
                self.assertIs(spy.call_args.args[0], executor)
        finally:
            executor.shutdown(wait=True)

    async def test_watch_emits_keepalive_and_proxy_headers(self):
        fake_watcher = MagicMock()
        fake_watcher.is_alive = True
        queue: asyncio.Queue = asyncio.Queue()

        async def _subscribe(job_id):
            return queue

        fake_watcher.subscribe = AsyncMock(side_effect=_subscribe)
        fake_watcher.unsubscribe = MagicMock()

        fake_request = MagicMock()
        fake_request.app.state.job_status_watcher = fake_watcher
        call_count = 0

        async def _is_disconnected():
            nonlocal call_count
            call_count += 1
            return call_count >= 3

        fake_request.is_disconnected = AsyncMock(side_effect=_is_disconnected)

        with patch.object(jobs_endpoint, "_SSE_KEEPALIVE_INTERVAL_SECONDS", 0.01):
            resp = await jobs_endpoint.watch_job_status(fake_request, id="job-1")
            self.assertEqual(resp.headers["cache-control"], "no-cache")
            self.assertEqual(resp.headers["x-accel-buffering"], "no")

            chunks = []
            async for chunk in resp.body_iterator:
                chunks.append(chunk)
            self.assertIn(": keep-alive\n\n", chunks)
            fake_watcher.unsubscribe.assert_called_once_with("job-1", queue)


if __name__ == "__main__":
    unittest.main()
