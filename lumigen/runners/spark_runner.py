from __future__ import annotations
import typing as t
import logging
import os
import re
from sqlglot.helper import ensure_list

if t.TYPE_CHECKING:
    from pyspark.sql import DataFrame
    from core.job_context import JobContext

from config.environment import settings
from core.job_context import RuntimeEnvironment
from core.runner import JobRunner
from core.config.job import JobMode, JobPropertiesModel
from core.engine_adapter.mixins import FetchStreamMixin
from utils.processes import submit_job
from utils.ssl import TrustStoreManager

logger = logging.getLogger(__name__)


_PASSWORD_REDACT_RE = re.compile(
    r'(-Djavax\.net\.ssl\.trustStorePassword=)(?:"(?:\\.|[^"])*"|\'(?:\\.|[^\'])*\'|[^\s]+)'
)


def _quote_java_opt_value(value: str) -> str:
    """Quotes a JVM -D property value only when it contains whitespace or quotes."""
    if any(ch.isspace() or ch in ('"', "'") for ch in value):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return value


def _add_spark_file(
    file_list: t.List[str],
    file_path: str,
    alias_prefix: str = "__lumigen_",
) -> str:
    """Adds `file_path` to a Spark --files list, avoiding basename collisions."""
    for entry in file_list:
        src_part, sep, alias_part = entry.partition("#")
        if src_part == file_path:
            return alias_part if sep else os.path.basename(file_path)

    used_names = {
        entry.split("#", 1)[1] if "#" in entry else os.path.basename(entry)
        for entry in file_list
    }
    base_name = os.path.basename(file_path)
    if base_name not in used_names:
        file_list.append(file_path)
        return base_name

    candidate = f"{alias_prefix}{base_name}"
    counter = 1
    while candidate in used_names:
        candidate = f"{alias_prefix}{counter}_{base_name}"
        counter += 1
    file_list.append(f"{file_path}#{candidate}")
    return candidate


def _resolve_spark_truststore(config: t.Any) -> t.Optional[t.Tuple[str, t.Optional[str], t.Optional[str]]]:
    """Resolves a pre-built or generated JKS truststore for Spark driver/executor JVM startup."""
    executor = getattr(config, "executor", None)
    truststore_path = getattr(executor, "truststore_path", None) if executor is not None else None
    if truststore_path:
        return (
            truststore_path,
            getattr(executor, "truststore_password", None),
            getattr(executor, "truststore_type", None),
        )
    ca_certs = [
        conn.ca_cert
        for conn in (getattr(config, "source", None), getattr(config, "sink", None))
        if conn is not None and getattr(conn, "ca_cert", None)
    ]
    if ca_certs:
        return TrustStoreManager.get_or_create_jks(ca_certs)
    return None


def _build_truststore_java_opts(
    path: str,
    password: t.Optional[str] = None,
    ts_type: t.Optional[str] = None,
) -> str:
    flags = [f"-Djavax.net.ssl.trustStore={_quote_java_opt_value(path)}"]
    if password:
        flags.append(f"-Djavax.net.ssl.trustStorePassword={_quote_java_opt_value(password)}")
    if ts_type:
        flags.append(f"-Djavax.net.ssl.trustStoreType={_quote_java_opt_value(ts_type)}")
    return " ".join(flags)


def _get_deploy_mode(spark_submit_options: t.Mapping[str, t.Any]) -> str:
    deploy_mode_vals = ensure_list(spark_submit_options.get("deploy-mode"))
    return str(deploy_mode_vals[-1]).strip().lower() if deploy_mode_vals else ""


def _build_spark_submit_args(runner: JobRunner) -> t.List[str]:
    spark_submit_options: t.Dict[str, t.Any] = dict(
        runner.config.job_properties.get("spark_submit_options", {}) or {}
    )
    truststore = _resolve_spark_truststore(runner.config)
    if truststore is not None:
        ts_path, ts_pass, ts_type = truststore
        deploy_mode = _get_deploy_mode(spark_submit_options)
        exec_cfg = getattr(getattr(runner.config, "executor", None), "config", None) or {}
        conf_items = [str(c) for c in ensure_list(spark_submit_options.get("conf", []))]

        # 1. Ship truststore file via --files (resolving basename collisions)
        existing_files_raw = spark_submit_options.get("files")
        file_list: t.List[str] = []
        if existing_files_raw:
            for entry in ensure_list(existing_files_raw):
                for item in str(entry).split(","):
                    stripped = item.strip()
                    if stripped and stripped not in file_list:
                        file_list.append(stripped)
        ts_shipped_name = _add_spark_file(file_list, ts_path)
        spark_submit_options["files"] = ",".join(file_list)

        driver_ts_path = f"./{ts_shipped_name}" if deploy_mode == "cluster" else ts_path
        executor_ts_path = f"./{ts_shipped_name}"
        driver_flags = _build_truststore_java_opts(driver_ts_path, ts_pass, ts_type)
        executor_flags = _build_truststore_java_opts(executor_ts_path, ts_pass, ts_type)

        # 2. Driver Java options (merge into existing --conf spark.driver.extraJavaOptions if present)
        driver_conf_idx: t.Optional[int] = None
        for idx, item in enumerate(conf_items):
            if item.startswith("spark.driver.extraJavaOptions="):
                driver_conf_idx = idx
                break
        if driver_conf_idx is not None:
            existing_driver_opts = conf_items[driver_conf_idx].split("=", 1)[1].strip()
            if "-Djavax.net.ssl.trustStore=" not in existing_driver_opts:
                merged_driver_opts = (
                    f"{existing_driver_opts} {driver_flags}".strip()
                    if existing_driver_opts
                    else driver_flags
                )
                conf_items[driver_conf_idx] = f"spark.driver.extraJavaOptions={merged_driver_opts}"
                spark_submit_options["conf"] = conf_items
        else:
            raw_driver_opts = spark_submit_options.get("driver-java-options")
            if raw_driver_opts:
                existing_driver_opts = " ".join(
                    str(x).strip() for x in ensure_list(raw_driver_opts) if str(x).strip()
                )
            else:
                existing_driver_opts = str(exec_cfg.get("spark.driver.extraJavaOptions", "") or "").strip()
            if "-Djavax.net.ssl.trustStore=" not in existing_driver_opts:
                spark_submit_options["driver-java-options"] = (
                    f"{existing_driver_opts} {driver_flags}".strip()
                    if existing_driver_opts
                    else driver_flags
                )

        # 3. Executor Java options via --conf spark.executor.extraJavaOptions=...
        exec_conf_idx: t.Optional[int] = None
        existing_exec_opts = str(exec_cfg.get("spark.executor.extraJavaOptions", "") or "").strip()
        for idx, item in enumerate(conf_items):
            if item.startswith("spark.executor.extraJavaOptions="):
                exec_conf_idx = idx
                existing_exec_opts = item.split("=", 1)[1].strip()
                break
        if "-Djavax.net.ssl.trustStore=" not in existing_exec_opts:
            merged_exec_opts = (
                f"{existing_exec_opts} {executor_flags}".strip()
                if existing_exec_opts
                else executor_flags
            )
            new_conf = f"spark.executor.extraJavaOptions={merged_exec_opts}"
            if exec_conf_idx is not None:
                conf_items[exec_conf_idx] = new_conf
            else:
                conf_items.append(new_conf)
            spark_submit_options["conf"] = conf_items

    spark_args: t.List[str] = []
    for k, v in spark_submit_options.items():
        for item in ensure_list(v):
            spark_args.append(f"--{k}")
            spark_args.append(str(item))
    return spark_args


class SparkJobRunner(JobRunner):
    """Runs the ETL job within a running Spark context."""

    @property
    def runtime_environment(self) -> RuntimeEnvironment:
        return RuntimeEnvironment.SPARK

    def submit(
        self,
        config_path: str = "",
        driver_script_path: t.Optional[str] = None,
    ) -> t.Optional[int]:
        """Constructs and submits the job via spark-submit."""
        spark_submit_env = JobPropertiesModel(**self.config.job_properties).spark_submit_env or {}
        for env_var in spark_submit_env:
            os.environ[env_var] = spark_submit_env[env_var]
        if spark_submit_env:
            settings.reload()

        if not settings.SPARK_HOME or not os.path.isdir(settings.SPARK_HOME):
            logger.critical(f"Could not find valid SPARK_HOME: '{settings.SPARK_HOME}'")
            return 1

        if not os.path.isfile(os.path.join(settings.SPARK_HOME, "bin", settings.SPARK_EXECUTABLE)):
            logger.critical(f"Could not find valid SPARK_EXECUTABLE={settings.SPARK_EXECUTABLE} in $SPARK_HOME/bin/")
            return 1

        spark_args = _build_spark_submit_args(self)

        resolved_config_arg: t.Optional[str] = None
        if config_path:
            abs_config_path = os.path.abspath(config_path)
            submit_opts = self.config.job_properties.get("spark_submit_options", {}) or {}
            if _get_deploy_mode(submit_opts) == "cluster":
                file_list: t.List[str] = []
                files_arg_idx: t.Optional[int] = None
                for idx in range(0, len(spark_args) - 1, 2):
                    if spark_args[idx] == "--files":
                        files_arg_idx = idx
                        for item in spark_args[idx + 1].split(","):
                            stripped = item.strip()
                            if stripped and stripped not in file_list:
                                file_list.append(stripped)
                        break
                shipped_cfg_name = _add_spark_file(file_list, abs_config_path)
                if files_arg_idx is not None:
                    spark_args[files_arg_idx + 1] = ",".join(file_list)
                else:
                    spark_args.extend(["--files", ",".join(file_list)])
                resolved_config_arg = f"./{shipped_cfg_name}"
            else:
                resolved_config_arg = abs_config_path

        main_script_path = (
            os.path.abspath(driver_script_path)
            if driver_script_path
            else os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "main.py"))
        )

        spark_submit_cmd = [
            os.path.join(settings.SPARK_HOME, "bin", settings.SPARK_EXECUTABLE),
            *spark_args,
            main_script_path,
            "--spark-driver",
        ]
        if resolved_config_arg:
            spark_submit_cmd.extend(["--config", resolved_config_arg])

        redacted_cmd = _PASSWORD_REDACT_RE.sub(r"\1***", " ".join(spark_submit_cmd))
        logger.info(f"Submitting Spark job with command: {redacted_cmd}")
        return submit_job(spark_submit_cmd)

    def _read_data(self, context: JobContext) -> t.Iterator[DataFrame]:
        """Implements the read logic specifically for PySpark DataFrames."""
        reader = context.source_adapter
        job_props = context.job_props_model
        job_mode = job_props.job_mode
        query = self._get_source_query(context)

        if job_mode == JobMode.STREAMING:
            if not isinstance(reader, FetchStreamMixin):
                e = NotImplementedError(f"Streaming mode is not supported by {reader.__class__.__name__}.")
                logger.error(e)
                raise e
            yield from reader.fetch_stream_df(query)
        else:
            yield reader.fetch_pyspark_df(query)
        return

    @property
    def requires_sequential_watermarks(self) -> bool:
        # Spark processes the entire incremental dataset as one atomic
        # DataFrame, so it can calculate the true max watermark without
        # needing the source rows to be pre-sorted.
        return False
