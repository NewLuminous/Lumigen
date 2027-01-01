from __future__ import annotations
import argparse
import logging
import os
import sys

from config.environment import settings
from config.logging_config import setup_logger

logger = logging.getLogger(__name__)


def main():
    setup_logger(settings.LOG_LEVEL.upper())

    # Defer heavy imports until after logging is configured
    # so CLI runs capture import-time DEBUG/INFO logs without side effects when importing this module.
    from core.config.loader import load_config, resolve_config_file
    from core.engine_context import SQLContextManager
    from core.runner import get_runner
    from runners.spark_runner import SparkJobRunner

    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("-c", "--config", type=str, required=False, default="", help="Config file")

    # internal flag, MUST NOT be provided by user
    arg_parser.add_argument("--spark-driver", action="store_true", help=argparse.SUPPRESS)

    args = arg_parser.parse_args()
    exit_code = 0
    try:
        config_filepath = str(resolve_config_file(args.config))
        job_cfg = load_config(path=config_filepath)
        for env_var in job_cfg.env:
            os.environ[env_var] = job_cfg.env[env_var]
        if job_cfg.env:
            settings.reload()
            logging.getLogger().setLevel(settings.LOG_LEVEL)

        if args.spark_driver:
            # --- SPARK DRIVER MODE ---
            logger.info("Running in Spark Driver mode.")
            with SQLContextManager.get_instance() as manager:
                runner = SparkJobRunner(job_cfg)
                rc = runner.run()
                exit_code = rc if rc is not None else 0
        else:
            # --- LAUNCHER MODE (default) ---
            logger.info("Running in Launcher mode.")
            with SQLContextManager.get_instance() as manager:
                runner = get_runner(job_cfg)

                # Check the type of the runner to decide how to execute it
                if isinstance(runner, SparkJobRunner):
                    # Spark jobs are submitted as a separate process with the --spark-driver flag.
                    rc = runner.submit(config_filepath, driver_script_path=os.path.abspath(__file__))
                    exit_code = rc if rc is not None else 1
                else:
                    # Other runners (Python, SeaTunnel, etc.) run in the current process.
                    rc = runner.run()
                    exit_code = rc if rc is not None else 0

        if exit_code == 0:
            logger.info("Job completed successfully.")
        else:
            logger.error(f"Job failed with exit code {exit_code}.")
    except SystemExit as e:
        exit_code = e.code if isinstance(e.code, int) else (1 if e.code else 0)
    except KeyboardInterrupt:
        logger.warning("Job execution interrupted by user.")
        exit_code = 130
    except Exception:
        logger.critical("Job execution failed with an unhandled exception.", exc_info=True)
        exit_code = 1
    finally:
        logger.info(f"Application shutting down with exit code {exit_code}.")
        sys.exit(exit_code)


if __name__ == '__main__':
    main()