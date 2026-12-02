import typing as t
from fastapi import HTTPException, Request
import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
from api.config import settings
from api.integrations.base_adapter import JobManagerAdapter
from api.integrations.docker.adapter import get_docker_adapter
from api.integrations.kubernetes.adapter import get_kubernetes_adapter


_logger = logging.getLogger(__name__)
_job_manager_instance: JobManagerAdapter = None
_adapter_lock: t.Optional[asyncio.Lock] = None # For thread-safe initialization (lazily created per process/loop)

async def get_job_manager() -> JobManagerAdapter:
    global _job_manager_instance, _adapter_lock
    if _job_manager_instance is None:
        if _adapter_lock is None:
            _adapter_lock = asyncio.Lock()
        async with _adapter_lock:
            if _job_manager_instance is None:
                if settings.JOB_MANAGER_TYPE.lower() == "kubernetes":
                    _logger.info("Using Kubernetes job manager.")
                    _job_manager_instance = get_kubernetes_adapter()
                elif settings.JOB_MANAGER_TYPE.lower() == "docker":
                    _logger.info("Using Docker job manager.")
                    _job_manager_instance = get_docker_adapter()
                else:
                     raise ValueError(f"Unsupported JOB_MANAGER_TYPE: {settings.JOB_MANAGER_TYPE}")

    if _job_manager_instance is None:
        raise HTTPException(status_code=500, detail="Job manager could not be initialized.")

    return _job_manager_instance

async def get_custom_executor(request: Request) -> ThreadPoolExecutor:
    if hasattr(request.app.state, "custom_blocking_task_executor"):
        return request.app.state.custom_blocking_task_executor
    else:
        _logger.warning("WARNING: Custom executor not found in app.state. Falling back to default asyncio behavior (less ideal).")
        return None


async def get_preview_semaphore(request: Request) -> asyncio.Semaphore:
    """Returns the per-process preview concurrency semaphore owned by the API lifespan."""
    semaphore = getattr(request.app.state, "preview_job_semaphore", None)
    if semaphore is None:
        semaphore = asyncio.Semaphore(settings.PREVIEW_JOB_CONCURRENCY_LIMIT)
        request.app.state.preview_job_semaphore = semaphore
    return semaphore