import asyncio
import logging
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from concurrent.futures import ThreadPoolExecutor

from api.config import settings
from config.logging_config import setup_logger
setup_logger(level=settings.LOG_LEVEL.upper())
logging.getLogger("core.config.root").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)
middleware_logger = logging.getLogger("api.middleware")

from api.endpoints import v1
from api.services.job_previewer import shutdown_preview_executor
from core.engine_context import SQLContextManager, SparkStatus


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize the custom blocking thread pool executor
    executor = ThreadPoolExecutor(
        max_workers=settings.MAX_WORKER_THREADS,
        thread_name_prefix="custom_blocking_pool"
    )
    app.state.custom_blocking_task_executor = executor
    app.state.preview_job_semaphore = asyncio.Semaphore(settings.PREVIEW_JOB_CONCURRENCY_LIMIT)
    logger.info(f"Custom ThreadPoolExecutor initialized with max_workers={settings.MAX_WORKER_THREADS}")

    from api.services.embedded_spark import start_embedded_spark_session
    from api.dependencies import get_job_manager
    from api.services.watcher import JobStatusWatcher
    from api.services.reconciler import JobReconciler

    # Background Spark Session initialization
    start_embedded_spark_session()

    watcher = JobStatusWatcher(
        max_retries=3,
        poll_interval=settings.JOB_WATCHER_POLL_INTERVAL_SECONDS,
    )
    app.state.job_status_watcher = watcher
    reconciler = None

    try:
        job_manager = await get_job_manager()

        # Start the UI Watcher (Fast polling, only for active SSE clients)
        watcher.start(job_manager, executor)

        # Start the Global Reconciler (Slow polling, heals unattended jobs)
        if settings.ENABLE_RECONCILER:
            leader_elector = None
            if settings.JOB_MANAGER_TYPE.lower() == "kubernetes":
                from api.integrations.kubernetes.leader_election import K8sLeaseElector
                leader_elector = K8sLeaseElector(
                    namespace=job_manager.namespace,
                    lease_name=settings.RECONCILER_LEASE_NAME,
                    lease_duration_seconds=settings.RECONCILER_LEASE_DURATION_SECONDS,
                )
            reconciler = JobReconciler(
                interval_seconds=settings.RECONCILER_INTERVAL_SECONDS,
                leader_elector=leader_elector,
            )
            reconciler.start(job_manager, executor)
            app.state.job_reconciler = reconciler

        yield
    finally:
        if reconciler is not None:
            logger.info("Shutting down JobReconciler...")
            await reconciler.stop()
            logger.info("JobReconciler shut down.")

        logger.info("Shutting down JobStatusWatcher...")
        await watcher.stop()
        logger.info("JobStatusWatcher shut down.")

        logger.info("Shutting down Custom ThreadPoolExecutor...")
        # Allow pending tasks to complete, but don't wait indefinitely
        executor.shutdown(wait=True)
        logger.info("Custom ThreadPoolExecutor shut down.")

        shutdown_preview_executor(wait=True)
        SQLContextManager.get_instance().close()

app = FastAPI(title=settings.PROJECT_NAME, lifespan=lifespan)    

# Set up CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this appropriately in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API routes
app.include_router(v1.connection.router, prefix=f"{settings.API_PREFIX_V1}/connection", tags=["connection"])
app.include_router(v1.jobs.router, prefix=f"{settings.API_PREFIX_V1}/jobs", tags=["jobs"])

@app.middleware("http")
async def audit_log(request: Request, call_next):
    middleware_logger.info(f"Request: {request.method} {request.url.path}")
    try:
        response = await call_next(request)
        middleware_logger.info(f"Response: {response.status_code}")
        return response
    except Exception as e:
        middleware_logger.error(f"Request failed: {str(e)}")
        raise

@app.get("/")
async def root():
    """Root endpoint for health checks and basic information"""
    return {
        "application": settings.PROJECT_NAME,
        "status": "operational",
        "docs_url": "/docs"
    }


@app.get("/health/live")
async def liveness_probe():
    """Liveness endpoint indicating the API process event loop is responsive."""
    return {"status": "alive"}


@app.get("/health/ready")
async def readiness_probe():
    """Readiness endpoint gating traffic until embedded Spark finishes initializing (when required)."""
    spark_status = SQLContextManager.get_instance().get_spark_status()
    if not settings.SPARK_READY_REQUIRED_FOR_READINESS or spark_status == SparkStatus.READY:
        return {"status": "ready", "spark_status": str(spark_status)}
    return JSONResponse(
        status_code=503,
        content={"status": "not_ready", "spark_status": str(spark_status)},
    )