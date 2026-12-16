"""Structured JSON logging: one request id, one line per event, stderr only.

The response contract owns stdout, so every log record goes to stderr. Records
carry counts and field paths, never holdings, tickers, sector names, objective
text, or any other input value: a log line must stay useless to anyone who
intercepts it but sufficient to reconstruct which stage ran and how it ended.
"""

import json
import logging
import sys
import uuid
from datetime import UTC, datetime

LOGGER_NAME = "portfolio_rebalancer"
REQUEST_ID_PREFIX = "req_"

# Attributes every LogRecord already carries; anything else in record.__dict__
# came from the ``extra`` mapping and belongs in the JSON payload.
_RESERVED_ATTRIBUTES = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "message",
        "module",
        "msecs",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "thread",
        "threadName",
        "taskName",
    }
)


# The complete set of non-fixed keys a structured record may carry. The
# formatter drops anything else, so a stray ``extra`` value can never reach
# stderr even if a future caller passes one: the whitelist is enforced here,
# not only checked by the test suite.
_WHITELISTED_EXTRA_KEYS = frozenset(
    {
        "assumption_count",
        "check_count",
        "codes",
        "constraint_count",
        "document_count",
        "error_class",
        "error_count",
        "factor_count",
        "field_paths",
        "lot_count",
        "metric_count",
        "order_count",
        "repair_count",
        "sector_count",
        "stage",
        "trade_count",
        "unknown_count",
        "violation_count",
        "warning_count",
    }
)


def new_request_id() -> str:
    """Return a fresh request id that ties every log line of one call together."""

    return f"{REQUEST_ID_PREFIX}{uuid.uuid4().hex[:12]}"


class JsonFormatter(logging.Formatter):
    """Render a log record as one JSON object with a fixed field set."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC)
            .isoformat()
            .replace("+00:00", "Z"),
            "level": record.levelname,
            "event": record.getMessage(),
            "request_id": getattr(record, "request_id", None),
            "module": record.module,
            "status": getattr(record, "status", None),
            "duration_ms": getattr(record, "duration_ms", None),
            "code": getattr(record, "code", None),
        }
        for key, value in record.__dict__.items():
            if (
                key in _WHITELISTED_EXTRA_KEYS
                and key not in _RESERVED_ATTRIBUTES
                and key not in payload
            ):
                payload[key] = value
        return json.dumps(payload, ensure_ascii=False, allow_nan=False)


def configure_logging(level: str | int = "INFO") -> logging.Logger:
    """Attach a single JSON handler to the package logger, replacing any prior one."""

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    for existing in list(logger.handlers):
        logger.removeHandler(existing)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.propagate = False
    return logger
