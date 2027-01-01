import logging
import sys
import typing as t


class _ExitCapableMixin:
    """
    Mixin that adds the ability to exit the program on critical errors.
    """

    def critical(self, msg: t.Any, *args, exit_on_call: bool = False, **kwargs):
        """
        Logs a message with level CRITICAL.

        If exit_on_call is True, the program terminates with exit code 1.
        """
        kwargs["stacklevel"] = kwargs.get("stacklevel", 1) + 1
        super().critical(msg, *args, **kwargs)
        if exit_on_call:
            sys.exit(1)

    def exception(self, msg: t.Any, *args, exit_on_call: bool = False, **kwargs):
        """
        Logs a message with level ERROR and exception information.

        This method should only be called from an exception handler. It
        behaves like logger.error() but adds exception information to the
        log.

        If exit_on_call is True, the program terminates with exit code 1.
        """
        kwargs["stacklevel"] = kwargs.get("stacklevel", 1) + 1
        super().exception(msg, *args, **kwargs)
        if exit_on_call:
            sys.exit(1)


class ExitCapableLogger(_ExitCapableMixin, logging.Logger):
    """A custom logger class supporting `exit_on_call`."""


class ExitCapableRootLogger(_ExitCapableMixin, logging.RootLogger):
    """A custom root logger class supporting `exit_on_call`."""


def setup_logger(level: t.Union[int, str] = logging.INFO, log_file: t.Optional[str] = None) -> logging.Logger:
    """
    Configures and returns the root logger using the ExitCapableLogger class.

    This function should be called ONCE at the start of the application.
    """
    if isinstance(level, str):
        level = level.strip().upper()

    root_logger = logging.getLogger()
    formatter = logging.Formatter('%(asctime)s %(levelname)s %(name)s: %(message)s')

    # Console handler
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    new_handlers: t.List[logging.Handler] = [stream_handler]

    # File handler
    if log_file:
        try:
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
        except Exception:
            for handler in new_handlers:
                handler.close()
            raise
        file_handler.setFormatter(formatter)
        new_handlers.append(file_handler)

    try:
        root_logger.setLevel(level)
    except Exception:
        for handler in new_handlers:
            handler.close()
        raise

    logging.setLoggerClass(ExitCapableLogger)

    if isinstance(root_logger, logging.RootLogger) and not isinstance(root_logger, _ExitCapableMixin):
        root_logger.__class__ = ExitCapableRootLogger

    for existing in list(logging.Logger.manager.loggerDict.values()):
        if type(existing) is logging.Logger:
            existing.__class__ = ExitCapableLogger

    # Avoid adding duplicate handlers and close replaced ones to prevent FD leaks
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        handler.close()

    for handler in new_handlers:
        root_logger.addHandler(handler)

    return root_logger
