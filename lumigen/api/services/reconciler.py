import typing as t
import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor

from api.integrations.base_adapter import JobManagerAdapter

logger = logging.getLogger(__name__)

class JobReconciler:
    """
    Global background service that acts as a Kubernetes Operator loop.
    It periodically scans the entire environment for orphaned or failed resources
    and autonomously heals them, regardless of active UI clients.
    """
    def __init__(self, interval_seconds: int = 60, leader_elector: t.Optional[t.Any] = None):
        self.interval_seconds = interval_seconds
        self._leader_elector = leader_elector
        self._task: t.Optional[asyncio.Task] = None
        self._job_manager: t.Optional[JobManagerAdapter] = None
        self._executor: t.Optional[ThreadPoolExecutor] = None

    def start(self, job_manager: JobManagerAdapter, executor: ThreadPoolExecutor):
        if self._task and not self._task.done():
            return

        self._job_manager = job_manager
        self._executor = executor
        self._task = asyncio.create_task(self._reconcile_loop())
        logger.info(f"JobReconciler started. Polling every {self.interval_seconds}s.")

    async def stop(self):
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        if self._leader_elector is not None:
            loop = asyncio.get_running_loop()
            try:
                await loop.run_in_executor(self._executor, self._leader_elector.release)
            except Exception as e:
                logger.debug(f"Ignored error releasing JobReconciler leader lease: {e}")
        logger.info("JobReconciler stopped.")

    async def _reconcile_loop(self):
        loop = asyncio.get_running_loop()
        min_sleep = min(1.0, self.interval_seconds)
        while True:
            cycle_start = time.monotonic()
            try:
                if self._leader_elector is not None:
                    is_leader = await loop.run_in_executor(
                        self._executor,
                        self._leader_elector.try_acquire_or_renew,
                    )
                    if not is_leader:
                        logger.debug("JobReconciler standby: skipping reconciliation cycle.")
                        await asyncio.sleep(max(self.interval_seconds - (time.monotonic() - cycle_start), min_sleep))
                        continue

                # Run the global auto-healing routine
                await loop.run_in_executor(
                    self._executor,
                    self._job_manager.auto_heal_routine,
                )

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"JobReconciler loop encountered an error: {e}", exc_info=True)

            # Sleep for a longer interval so we don't spam K8s
            await asyncio.sleep(max(self.interval_seconds - (time.monotonic() - cycle_start), min_sleep))