from __future__ import annotations
import typing as t
import logging
import os
import argparse
import re
import sys
from sqlglot.helper import ensure_list

from config.environment import settings
from config.logging_config import setup_logger
setup_logger(settings.LOG_LEVEL.upper())
logger = logging.getLogger(__name__)

from core.config.loader import load_config
from core.config.job import JobPropertiesModel
from core.engine_context import SQLContextManager
from core.runner import JobRunner, get_runner
from utils.processes import submit_job
from utils.ssl import TrustStoreManager
from runners.spark_runner import SparkJobRunner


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
    flags = [f"-Djavax.net.ssl.trustStore={path}"]
    if password:
        flags.append(f"-Djavax.net.ssl.trustStorePassword={password}")
    if ts_type:
        flags.append(f"-Djavax.net.ssl.trustStoreType={ts_type}")
    return " ".join(flags)


def _build_spark_submit_args(runner: JobRunner) -> t.List[str]:
    spark_submit_options: t.Dict[str, t.Any] = dict(
        runner.config.job_properties.get("spark_submit_options", {}) or {}
    )
    truststore = _resolve_spark_truststore(runner.config)
    if truststore is not None:
        ts_path, ts_pass, ts_type = truststore
        deploy_mode = str(spark_submit_options.get("deploy-mode", "")).strip().lower()
        driver_ts_path = f"./{os.path.basename(ts_path)}" if deploy_mode == "cluster" else ts_path
        executor_ts_path = f"./{os.path.basename(ts_path)}"
        driver_flags = _build_truststore_java_opts(driver_ts_path, ts_pass, ts_type)
        executor_flags = _build_truststore_java_opts(executor_ts_path, ts_pass, ts_type)
        exec_cfg = getattr(getattr(runner.config, "executor", None), "config", None) or {}

        # 1. Driver Java options (must be set before the Driver JVM starts)
        existing_driver_opts = str(
            spark_submit_options.get("driver-java-options")
            or exec_cfg.get("spark.driver.extraJavaOptions", "")
            or ""
        ).strip()
        if "-Djavax.net.ssl.trustStore=" not in existing_driver_opts:
            spark_submit_options["driver-java-options"] = (
                f"{existing_driver_opts} {driver_flags}".strip()
                if existing_driver_opts
                else driver_flags
            )

        # 2. Ship truststore file via --files
        existing_files_raw = spark_submit_options.get("files")
        file_list: t.List[str] = []
        if existing_files_raw:
            for entry in ensure_list(existing_files_raw):
                for item in str(entry).split(","):
                    stripped = item.strip()
                    if stripped and stripped not in file_list:
                        file_list.append(stripped)
        if ts_path not in file_list:
            file_list.append(ts_path)
        spark_submit_options["files"] = ",".join(file_list)

        # 3. Executor Java options via --conf spark.executor.extraJavaOptions=...
        conf_items = [str(c) for c in ensure_list(spark_submit_options.get("conf", []))]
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


def run_spark_job(runner: JobRunner, config_path: str) -> int | None:
    """Constructs and runs the spark-submit command."""
    if not settings.SPARK_HOME or not os.path.exists(settings.SPARK_HOME):
        logger.critical(f"Could not find valid SPARK_HOME: '{settings.SPARK_HOME}'", exit_on_call=True)
        return 1
    
    if not os.path.isfile(os.path.join(settings.SPARK_HOME, "bin", settings.SPARK_EXECUTABLE)):
        logger.critical(f"Could not find valid SPARK_EXECUTABLE={settings.SPARK_EXECUTABLE} in $SPARK_HOME/bin/", exit_on_call=True)
        return 1

    spark_args = _build_spark_submit_args(runner)

    main_script_path = os.path.abspath(__file__)

    spark_submit_cmd = [
        os.path.join(settings.SPARK_HOME, "bin", settings.SPARK_EXECUTABLE),
        *spark_args,
        main_script_path,
        "--spark-driver",
    ]
    if config_path:
        spark_submit_cmd.extend(["--config", config_path])

    redacted_cmd = re.sub(
        r"(-Djavax\.net\.ssl\.trustStorePassword=)[^\s]+",
        r"\1***",
        " ".join(spark_submit_cmd),
    )
    logger.info(f"Submitting Spark job with command: {redacted_cmd}")
    return submit_job(spark_submit_cmd)

def main():
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("-c", "--config", type=str, required=False, default="", help="Config file")

    # internal flag, MUST NOT be provided by user
    arg_parser.add_argument("--spark-driver", action="store_true", help=argparse.SUPPRESS)
    
    args = arg_parser.parse_args()
    job_cfg = load_config(path=args.config)
    for env_var in job_cfg.env:
        os.environ[env_var] = job_cfg.env[env_var]

    if args.spark_driver:
        # --- SPARK DRIVER MODE ---
        logger.info("Running in Spark Driver mode.")
        with SQLContextManager.get_instance() as manager:
            runner = SparkJobRunner(job_cfg)
            runner.run()
        sys.exit(0)

    # --- LAUNCHER MODE (default) ---
    exit_code = 0
    try:
        logger.info("Running in Launcher mode.")
        with SQLContextManager.get_instance() as manager:
            runner = get_runner(job_cfg)

            # Check the type of the runner to decide how to execute it
            if isinstance(runner, SparkJobRunner):
                spark_submit_env = JobPropertiesModel(**job_cfg.job_properties).spark_submit_env
                for env_var in spark_submit_env:
                    os.environ[env_var] = spark_submit_env[env_var]

                # Spark jobs should be submitted as a separate process with the --spark-driver flag.
                rc = run_spark_job(runner, args.config)
                exit_code = rc if rc is not None else 1
            else:
                # Other runners (Python, etc.) can run in the current process
                runner.run()

        if exit_code == 0:
            logger.info("Job completed successfully.")
        else:
            logger.error(f"Job failed with exit code {exit_code}.")
    except Exception as e:
        logger.critical("Job execution failed with an unhandled exception.", exc_info=True)
        exit_code = 1
    finally:
        logger.info(f"Application shutting down with exit code {exit_code}.")
        sys.exit(exit_code)

if __name__ == '__main__':
    main()