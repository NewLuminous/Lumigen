import logging
import threading
import typing as t

from api.config import settings
from core.engine_context import SQLContextManager, SparkStatus

logger = logging.getLogger(__name__)

_init_thread_lock = threading.Lock()
_init_thread: t.Optional[threading.Thread] = None


def start_embedded_spark_session():
    """
    Initializes an embedded, in-process Spark session tailored specifically for the API server.
    """
    global _init_thread

    context_manager = SQLContextManager.get_instance()
    status = context_manager.get_spark_status()
    if status in (SparkStatus.READY, SparkStatus.INITIALIZING):
        return

    with _init_thread_lock:
        status = context_manager.get_spark_status()
        if status in (SparkStatus.READY, SparkStatus.INITIALIZING):
            return
        if _init_thread is not None and _init_thread.is_alive():
            return

        def _init_spark():
            from pyspark.conf import SparkConf

            spark_conf = SparkConf(loadDefaults=False)
            spark_conf.setMaster(settings.EMBEDDED_SPARK_MASTER)
            spark_conf.set("spark.driver.memory", settings.EMBEDDED_SPARK_DRIVER_MEMORY)
            spark_conf.set("spark.ui.enabled", "false")
            spark_conf.set("spark.sql.shuffle.partitions", str(settings.EMBEDDED_SPARK_SHUFFLE_PARTITIONS))
            spark_conf.set("spark.eventLog.enabled", "false")
            spark_conf.set("spark.scheduler.mode", "FAIR")

            # Bind strictly to loopback to avoid container hostname DNS resolution issues
            spark_conf.set("spark.driver.host", "127.0.0.1")
            spark_conf.set("spark.driver.bindAddress", "127.0.0.1")

            # Relax timeouts for web server background idle periods
            spark_conf.set("spark.network.timeout", "800s")
            spark_conf.set("spark.executor.heartbeatInterval", "60s")
            spark_conf.set("spark.rpc.askTimeout", "120s")
            spark_conf.set("spark.rpc.lookupTimeout", "120s")

            try:
                spark = context_manager.get_spark_session(
                    app_name="Job runner API",
                    conf=spark_conf,
                    hive_support=False,
                    log_level="WARN",
                )
            except Exception:
                return
            try:
                jvm = spark.sparkContext._jvm
                Level = jvm.org.apache.logging.log4j.Level
                Configurator = jvm.org.apache.logging.log4j.core.config.Configurator

                Configurator.setLevel("org.apache.spark.scheduler.FairSchedulableBuilder", Level.ERROR)
                Configurator.setLevel("org.apache.spark.sql.execution.datasources.jdbc.JDBCRDD", Level.ERROR)
                logger.debug("Successfully configured embedded Spark loggers.")
            except Exception as e:
                logger.warning(f"Failed to configure specific Spark log levels: {e}")

        # Run in a background daemon thread so it does not block FastAPI startup
        _init_thread = threading.Thread(
            target=_init_spark,
            daemon=True,
            name="EmbeddedSparkInitThread",
        )
        _init_thread.start()