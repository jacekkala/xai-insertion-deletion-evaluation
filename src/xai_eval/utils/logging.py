from __future__ import annotations
import logging
from pathlib import Path


def setup_logger(
    name: str,
    log_file: str | None = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """
    Configure a logger with console and optional file output.

    Safe to call repeatedly:
    - avoids duplicate handlers,
    - switches the file handler when the run directory changes,
    - preserves existing logs when resuming an experiment.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S",)

    # Keep at most one console handler.
    console_handlers = [handler for handler in logger.handlers if type(handler) is logging.StreamHandler]

    if not console_handlers:
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        logger.addHandler(console)

    # Remove existing file handlers if they target a different file.
    requested_file = (str(Path(log_file).expanduser().resolve()) if log_file is not None else None)

    for handler in logger.handlers[:]:
        if isinstance(handler, logging.FileHandler):
            current_file = str(Path(handler.baseFilename).resolve())

            if current_file != requested_file:
                logger.removeHandler(handler)
                handler.close()

    # Add a file handler only if the requested file is not already used.
    if requested_file is not None:
        has_file_handler = any(
            isinstance(handler, logging.FileHandler)
            and str(Path(handler.baseFilename).resolve()) == requested_file
            for handler in logger.handlers
        )

        if not has_file_handler:
            Path(requested_file).parent.mkdir(parents=True, exist_ok=True,)
            file_handler = logging.FileHandler(requested_file, mode="a", encoding="utf-8",)
            file_handler.setFormatter(fmt)
            logger.addHandler(file_handler)

    # Apply the current formatter to managed handlers.
    for handler in logger.handlers:
        handler.setFormatter(fmt)

    return logger
