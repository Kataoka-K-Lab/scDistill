"""Logging utilities for benchmarks.

Uses Python's standard logging module with file and console handlers.
Configured for unbuffered output to ensure real-time log display.
"""

import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

# Force unbuffered output for the entire process
os.environ["PYTHONUNBUFFERED"] = "1"


class FlushingStreamHandler(logging.StreamHandler):
    """StreamHandler that flushes after each emit for real-time output."""

    def emit(self, record):
        super().emit(record)
        self.flush()


def setup_logging(
    output_dir: Path,
    name: str = "benchmark",
    level: int = logging.INFO,
    console: bool = True,
) -> logging.Logger:
    """Set up logging with file and optional console output.

    Parameters
    ----------
    output_dir : Path
        Directory for log files.
    name : str, default="benchmark"
        Logger name and log file prefix.
    level : int, default=logging.INFO
        Logging level.
    console : bool, default=True
        Also log to console.

    Returns
    -------
    logging.Logger
        Configured logger.

    Examples
    --------
    >>> logger = setup_logging(Path("results"), name="scenario1")
    >>> logger.info("Starting benchmark")
    >>> logger.info("Training complete")
    """
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{name}_{timestamp}.log"

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # File handler (always) - line buffered for real-time writes
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Console handler (optional) - with immediate flush
    if console:
        console_handler = FlushingStreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    logger.info(f"Log file: {log_path}")

    # Also configure scdistill loggers to use the same handlers
    scdistill_logger = logging.getLogger("scdistill")
    scdistill_logger.setLevel(level)
    scdistill_logger.handlers.clear()
    scdistill_logger.addHandler(file_handler)
    if console:
        scdistill_logger.addHandler(console_handler)

    return logger


def get_logger(name: str = "benchmark") -> logging.Logger:
    """Get existing logger by name.

    Parameters
    ----------
    name : str
        Logger name.

    Returns
    -------
    logging.Logger
        Logger instance.
    """
    return logging.getLogger(name)
