"""Structured logging setup using ``structlog`` and ``logging`` stdlib.

Provides JSON-formatted logs in production and human-readable coloured output
in development.  All loggers should be obtained via :func:`get_logger`.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog
from structlog.stdlib import BoundLogger

from common.config import get_config


def _configure_stdlib_logging(level: str, fmt: str) -> None:
    """Configure the standard library ``logging`` root logger."""
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    if fmt == "json":
        formatter = logging.Formatter(
            fmt="%(message)s",
            style="%",
        )
    else:
        formatter = logging.Formatter(
            fmt="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    for handler in handlers:
        handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(level)
    # Remove existing handlers to avoid duplicates on re-init
    for h in root.handlers[:]:
        root.removeHandler(h)
    for handler in handlers:
        root.addHandler(handler)


def configure_logging() -> None:
    """Idempotently configure structlog and stdlib logging."""
    cfg = get_config()
    level = cfg.logging.level
    fmt = cfg.logging.format

    shared_processors: list[structlog.types.Processor] = [
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
    ]

    if fmt == "json":
        processors = shared_processors + [structlog.processors.JSONRenderer()]
    else:
        processors = shared_processors + [
            structlog.dev.ConsoleRenderer(colors=True)
        ]

    structlog.configure(
        processors=processors,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    _configure_stdlib_logging(level, fmt)


def get_logger(name: str | None = None) -> BoundLogger:
    """Return a structlog :class:`~structlog.stdlib.BoundLogger`.

    Args:
        name: Logger namespace.  Defaults to the caller's ``__name__`` if
            not provided, but passing it explicitly is recommended.
    """
    return structlog.get_logger(name)
