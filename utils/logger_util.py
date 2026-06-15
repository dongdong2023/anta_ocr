import os
import sys
import threading
from pathlib import Path

from loguru import logger


_CONFIG_LOCK = threading.Lock()
_LOGGER_CONFIGURED = False
TIMING_TAGS = {"timing", "model_timing"}
MODEL_TAGS = {"model"}
PERFORMANCE_TAGS = TIMING_TAGS | MODEL_TAGS
HEARTBEAT_TAGS = {"heartbeat"}
MAIN_LOG_EXCLUDED_TAGS = PERFORMANCE_TAGS | HEARTBEAT_TAGS

CONSOLE_FORMAT = (
    "<green>{time:YYYYMMDD HH:mm:ss.SSS}</green> | "
    "<level>{message}</level>"
)
FILE_FORMAT = (
    "{time:YYYYMMDD HH:mm:ss.SSS} | "
    "{message}"
)


def _log_dir():
    if getattr(sys, "frozen", False):
        base_dir = Path(sys.executable).resolve().parent
    else:
        base_dir = Path(__file__).resolve().parent.parent

    candidate_dir = base_dir / "logs"
    try:
        candidate_dir.mkdir(parents=True, exist_ok=True)
        return candidate_dir
    except OSError:
        fallback_dir = Path.home() / "ocr_nwe_ui_fast_p0fix_logs"
        fallback_dir.mkdir(parents=True, exist_ok=True)
        return fallback_dir


def _resolve_console_sink():
    for sink in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__):
        if sink is not None:
            return sink
    return None


def _configure_logger():
    global _LOGGER_CONFIGURED
    if _LOGGER_CONFIGURED:
        return

    with _CONFIG_LOCK:
        if _LOGGER_CONFIGURED:
            return

        log_dir = _log_dir()

        logger.remove()
        logger.configure(extra={"tag": "app"})
        console_sink = _resolve_console_sink()
        if console_sink is not None:
            logger.add(
                console_sink,
                level="INFO",
                format=CONSOLE_FORMAT,
            )
        logger.add(
            os.fspath(log_dir / "{time:YYYYMMDD}.log"),
            level="INFO",
            filter=lambda record: record["extra"].get("tag") not in MAIN_LOG_EXCLUDED_TAGS,
            format=FILE_FORMAT,
            rotation="00:00",
            encoding="utf-8",
            delay=True,
        )
        logger.add(
            os.fspath(log_dir / "heartbeat_{time:YYYYMMDD}.log"),
            level="INFO",
            filter=lambda record: record["extra"].get("tag") in HEARTBEAT_TAGS,
            format=FILE_FORMAT,
            rotation="00:00",
            encoding="utf-8",
            delay=True,
        )
        logger.add(
            os.fspath(log_dir / "timing_{time:YYYYMMDD}.log"),
            level="INFO",
            filter=lambda record: record["extra"].get("tag") in PERFORMANCE_TAGS,
            format=FILE_FORMAT,
            rotation="00:00",
            encoding="utf-8",
            delay=True,
        )
        _LOGGER_CONFIGURED = True


class MyLogger:
    def __init__(self):
        _configure_logger()
        self.logger = logger

    def get_logger(self):
        return self.logger.bind(tag="app")

    def get_tag_logger(self, tag_name):
        return self.logger.bind(tag=tag_name)


mylog = MyLogger().get_logger()


def get_sftp_logger():
    return get_transfer_logger()


def get_transfer_logger():
    return MyLogger().get_tag_logger("transfer")


def get_timing_logger():
    return MyLogger().get_tag_logger("timing")


def get_model_timing_logger():
    return MyLogger().get_tag_logger("model_timing")


def get_heartbeat_logger():
    return MyLogger().get_tag_logger("heartbeat")
