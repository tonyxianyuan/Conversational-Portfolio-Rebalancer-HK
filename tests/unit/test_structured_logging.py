"""Structured logs carry one request id, counts, codes and field paths only.

A log line must be enough to reconstruct which stage ran and how it ended,
and useless to anyone who intercepts it: no ticker, sector, lot id, monetary
amount, objective text, or diagnostic message (which can quote a rejected
value in ``errors``) may appear.
"""

import json
import logging
from pathlib import Path
from typing import Any

import pytest

from portfolio_rebalancer.api import main, run_from_files
from portfolio_rebalancer.logging_config import (
    _WHITELISTED_EXTRA_KEYS,
    configure_logging,
)

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / "examples"
INPUT_FILENAMES = (
    "portfolio_state.json",
    "market_data.json",
    "user_objective.json",
    "calculation_config.json",
)
ALLOWED_KEYS = {
    "ts",
    "level",
    "event",
    "request_id",
    "module",
    "status",
    "duration_ms",
    "code",
    "stage",
    "document_count",
    "error_count",
    "codes",
    "field_paths",
    "assumption_count",
    "warning_count",
    "constraint_count",
    "violation_count",
    "unknown_count",
    "trade_count",
    "check_count",
    "repair_count",
    "metric_count",
    "sector_count",
    "factor_count",
    "lot_count",
    "order_count",
    "error_class",
}


def test_allowed_keys_match_the_enforced_whitelist() -> None:
    fixed = {
        "ts",
        "level",
        "event",
        "request_id",
        "module",
        "status",
        "duration_ms",
        "code",
    }
    expected = set(_WHITELISTED_EXTRA_KEYS) | fixed
    assert expected == ALLOWED_KEYS


def _paths(fixture: str) -> list[str]:
    return [str(EXAMPLES_DIR / fixture / name) for name in INPUT_FILENAMES]


def _records(stderr: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in stderr.splitlines():
        if not line.strip():
            continue
        record: dict[str, Any] = json.loads(line)
        records.append(record)
    return records


def _strings(value: object) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [text for item in value.values() for text in _strings(item)]
    if isinstance(value, list):
        return [text for item in value for text in _strings(item)]
    return []


def test_every_stage_logs_with_the_same_request_id(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(_paths("valid_minimal"))
    captured = capsys.readouterr()

    assert exit_code == 0
    records = _records(captured.err)
    request_ids = {record["request_id"] for record in records}
    assert len(request_ids) == 1
    request_id = next(iter(request_ids))
    assert isinstance(request_id, str)
    assert request_id.startswith("req_")

    stages = {
        record["stage"] for record in records if record["event"] == "stage_completed"
    }
    assert stages >= {
        "validation",
        "objective_text",
        "normalization",
        "feasibility",
        "verification",
        "analysis",
    }
    assert records[-1]["event"] == "validation_completed"
    assert records[-1]["module"] == "api"
    for record in records:
        assert set(record) <= ALLOWED_KEYS, record
        assert isinstance(record["ts"], str) and record["ts"].endswith("Z")
        assert record["level"] in {"INFO", "WARNING", "ERROR"}
        assert isinstance(record["duration_ms"], (int, float))
    pipeline_modules = {
        record["module"] for record in records if record["event"] == "stage_completed"
    }
    assert pipeline_modules == {"pipeline"}


def test_logs_contain_no_holding_lot_or_objective_text(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(_paths("valid_minimal"))
    captured = capsys.readouterr()

    records = _records(captured.err)
    serialized_strings = " ".join(
        text for record in records for text in _strings(record)
    )
    forbidden = (
        "AAA",
        "BBB",
        "CCC",
        "Technology",
        "Health Care",
        "Financials",
        "SYNTHETIC_BALANCED_3",
        "Maximize",
        "Sharpe",
        "AAA-2025-001",
        "CCC-2026-001",
        "10000",
        "150.0",
        "120.0",
        "0.45",
        "0.50",
    )
    for token in forbidden:
        assert token not in serialized_strings, token


def test_error_logs_name_field_paths_not_rejected_values(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(_paths("invalid_input"))
    captured = capsys.readouterr()

    records = _records(captured.err)
    validation = next(
        record
        for record in records
        if record.get("stage") == "validation" and record.get("status") == "INPUT_ERROR"
    )
    assert validation["error_count"] == 2
    assert validation["field_paths"] == ["base_currency", "positions[0].shares"]
    assert set(validation["codes"]) == {
        "FIELD_VALUE_OUT_OF_RANGE",
        "INVALID_FIELD_VALUE",
    }
    serialized_strings = " ".join(
        text for record in records for text in _strings(record)
    )
    # The rejected values USD and -5, and any quoted diagnostic message, stay
    # out of the logs; only the schema field paths and codes are recorded.
    assert "USD" not in serialized_strings
    assert "'HKD' was expected" not in serialized_strings
    assert "is less than the minimum" not in serialized_strings
    assert "Traceback" not in captured.err


def test_a_supplied_request_id_is_used_by_every_stage_record(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    response = json.loads(
        run_from_files(
            *(Path(path) for path in _paths("valid_minimal")),
            request_id="req_fixed_0001",
        )
    )
    captured = capsys.readouterr()

    assert response["status"] == "OK"
    records = _records(captured.err)
    assert records
    assert {record["request_id"] for record in records} == {"req_fixed_0001"}


def test_stage_records_are_counts_not_payloads(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main(_paths("insufficient_data"))
    captured = capsys.readouterr()

    records = _records(captured.err)
    normalization = next(
        record for record in records if record.get("stage") == "normalization"
    )
    assert normalization["status"] == "OK"
    assert normalization["warning_count"] == 1
    assert normalization["codes"] == ["MISSING_VOLATILITY"]
    assert normalization["field_paths"] == ["assets"]
    verification = next(
        record for record in records if record.get("stage") == "verification"
    )
    assert verification["status"] == "DATA_INSUFFICIENT"
    assert verification["trade_count"] == 0
    assert verification["error_count"] == 1
    assert verification["codes"] == ["MISSING_VOLATILITY"]
    assert verification["field_paths"] == ["assets"]
    assert "annual volatility is missing" not in captured.err


def test_formatter_drops_any_extra_key_outside_the_whitelist(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("INFO")
    logging.getLogger("portfolio_rebalancer").info(
        "probe",
        extra={
            "request_id": "req_probe",
            "stage": "probe",
            "ticker": "AAA",
            "holding": {"AAA": 100},
        },
    )
    captured = capsys.readouterr()
    records = _records(captured.err)

    assert len(records) == 1
    assert records[0]["stage"] == "probe"
    assert set(records[0]) <= ALLOWED_KEYS
    assert "AAA" not in captured.err
