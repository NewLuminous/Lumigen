from __future__ import annotations
import typing as t
import contextlib
import os
import re
import subprocess
import tempfile
import logging
from sqlglot.helper import ensure_list

if t.TYPE_CHECKING:
    from core.config.root import Config

from config.environment import settings
from core.config.connection import SeaTunnelConnectorConfig
from core.job_context import RuntimeEnvironment
from core.runner import JobRunner
from utils import hocon
from utils.errors import ConfigError
from utils.processes import submit_job

logger = logging.getLogger(__name__)


class SeaTunnelJobRunner(JobRunner):
    """
    Runs the ETL job by generating a SeaTunnel config and launching the
    appropriate SeaTunnel script.
    """

    @property
    def runtime_environment(self) -> RuntimeEnvironment:
        return RuntimeEnvironment.SEATUNNEL

    def __init__(self, config: Config):
        self.config = config

    def _read_data(self, context: t.Any) -> t.Iterator[t.Any]:
        raise NotImplementedError(
            "SeaTunnelJobRunner delegates execution to Apache SeaTunnel and does not read data in-process."
        )

    def run(self) -> t.Optional[int]:
        self._verify_environment()
        with self._generate_temp_config_file() as config_filepath:
            cmd = self._build_run_command(config_filepath)
            logger.info(f"Submitting SeaTunnel job with command: {' '.join(cmd)}")
            return submit_job(cmd)

    def _verify_environment(self) -> None:
        if not settings.SEATUNNEL_HOME or not os.path.isdir(settings.SEATUNNEL_HOME):
            e = FileNotFoundError(f"Could not find valid SEATUNNEL_HOME={settings.SEATUNNEL_HOME}")
            logger.critical(e)
            raise e

    @staticmethod
    def _normalize_seatunnel_transform(raw_transform: t.Any) -> t.Any:
        if isinstance(raw_transform, list):
            normalized = []
            for item in raw_transform:
                if isinstance(item, dict) and len(item) == 1 and "plugin_name" not in item:
                    plugin_name, opts = next(iter(item.items()))
                    if isinstance(opts, dict):
                        normalized.append({"plugin_name": plugin_name, **opts})
                        continue
                normalized.append(item)
            return normalized
        return raw_transform

    @contextlib.contextmanager
    def _generate_temp_config_file(self) -> t.Iterator[str]:
        """
        Generates the HOCON .conf file for SeaTunnel as a managed temporary file.

        Yields:
            The path to the temporary HOCON config file.
        """
        logger.info("Generating temporary config file for SeaTunnel job...")

        if not isinstance(self.config.source, SeaTunnelConnectorConfig):
            raise ConfigError(
                f"SeaTunnel runner requires 'source' to be a SeaTunnel connector config, got {type(self.config.source).__name__}."
            )
        if not isinstance(self.config.sink, SeaTunnelConnectorConfig):
            raise ConfigError(
                f"SeaTunnel runner requires 'sink' to be a SeaTunnel connector config, got {type(self.config.sink).__name__}."
            )

        seatunnel_cfg = {
            "env": self.config.job_properties.get("seatunnel_env") or {},
            "source": {
                self.config.source.type_: self.config.source.options,
            },
            "transform": self._normalize_seatunnel_transform(
                self.config.job_properties.get("seatunnel_transform") or {}
            ),
            "sink": {
                self.config.sink.type_: self.config.sink.options,
            },
        }
        cfg_string = hocon.dumps(seatunnel_cfg)

        temp_path: t.Optional[str] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w+",
                suffix=".conf",
                prefix="seatunnel_job_",
                delete=False,
                encoding="utf-8",
            ) as temp_config_file:
                temp_path = temp_config_file.name
                temp_config_file.write(cfg_string)
                temp_config_file.flush()
            logger.info(f"SeaTunnel config written to temporary file: {temp_path}")
            yield temp_path
        finally:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError as e:
                    logger.warning(f"Failed to remove temporary SeaTunnel config file '{temp_path}': {e}")

    def _build_run_command(self, config_filepath: str) -> t.List[str]:
        """Builds the final shell command to execute SeaTunnel."""
        exec_cfg = self.config.get_executor()

        if exec_cfg is None:
            script_path = os.path.join(settings.SEATUNNEL_HOME, "bin", "seatunnel.sh")
            if not os.path.isfile(script_path):
                e = FileNotFoundError(f"Could not find SeaTunnel launch script: '{script_path}'")
                logger.critical(e)
                raise e
            return [
                script_path,
                "--config", config_filepath,
                "-m", "local",
            ]

        if exec_cfg.type_ == "spark":
            spark_version = self._get_spark_version() or self._get_spark_version_from_context()
            try:
                spark_major_version = int(spark_version.split(".")[0])
            except (ValueError, AttributeError):
                spark_major_version = 3
            if spark_major_version <= 2:
                script_filename = "start-seatunnel-spark-2-connector-v2.sh"
            else:
                script_filename = "start-seatunnel-spark-3-connector-v2.sh"

            script_path = os.path.join(settings.SEATUNNEL_HOME, "bin", script_filename)
            if not os.path.isfile(script_path):
                e = FileNotFoundError(f"Could not find SeaTunnel launch script: '{script_path}'")
                logger.critical(e)
                raise e

            spark_opts: t.List[str] = []
            spark_submit_options = self.config.job_properties.get("spark_submit_options") or {}
            for k, v in spark_submit_options.items():
                for item in ensure_list(v):
                    spark_opts.extend([f"--{k}", str(item)])
            if getattr(exec_cfg, "app_name", None) and "name" not in spark_submit_options:
                spark_opts.extend(["--name", exec_cfg.app_name.replace(" ", "_")])

            return [
                script_path,
                *spark_opts,
                "--config", config_filepath,
            ]

        e = NotImplementedError(f"Execution engine '{exec_cfg.type_}' not supported by SeaTunnel runner.")
        logger.critical(e)
        raise e

    def _get_spark_version(self) -> t.Optional[str]:
        """Determines the Spark version for choosing the correct script."""
        if not settings.SPARK_HOME or not os.path.isdir(settings.SPARK_HOME):
            e = FileNotFoundError("SPARK_HOME not set or invalid, cannot determine Spark version for SeaTunnel.")
            logger.critical(e)
            raise e

        try:
            output = subprocess.run(
                [os.path.join(settings.SPARK_HOME, "bin", settings.SPARK_EXECUTABLE), "--version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=True,
            )
            regex = r"version\s+(\d+\.\d+(?:\.\d+)?)"
            match = re.search(regex, output.stdout)
            if match:
                version = match.group(1)
                logger.info(f"Detected Spark version: {version}")
                return version
        except (subprocess.CalledProcessError, FileNotFoundError, OSError) as e:
            logger.error(f"Could not check Spark version via {settings.SPARK_EXECUTABLE}. Error: {e}")

        logger.warning(f"Failed to determine Spark version via {settings.SPARK_EXECUTABLE}.")
        return None

    def _get_spark_version_from_context(self) -> t.Optional[str]:
        try:
            findspark_initialized = False
            try:
                from pyspark.sql import SparkSession
            except ImportError:
                import findspark
                findspark.init(settings.SPARK_HOME)
                findspark_initialized = True
                from pyspark.sql import SparkSession

            active_spark = SparkSession.getActiveSession()
            if active_spark is not None:
                return active_spark.version

            if not findspark_initialized:
                import findspark
                findspark.init(settings.SPARK_HOME)

            spark = SparkSession.builder.getOrCreate()
            try:
                return spark.version
            finally:
                spark.stop()
        except Exception as e:
            logger.warning(f"Failed to determine Spark version from SparkSession context: {e}")
            return None
