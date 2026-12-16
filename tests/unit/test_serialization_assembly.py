"""The response assembler must emit one complete, schema-valid envelope.

An ``OK`` response always carries every analysis section. When optional input
is absent a single figure becomes ``null`` inside its block, with a warning
naming the condition — the container itself is never dropped or published as an
empty object. These tests pin that partial-data behaviour and the canonical
ordering of the warning array.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from portfolio_rebalancer.api import run_from_files
from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.models import (
    ConstraintUnit,
    Diagnostic,
    Rounding,
    canonical_diagnostics,
)
from portfolio_rebalancer.serialization import build_ok_response
from portfolio_rebalancer.verification import Check, ComplianceReport

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / "examples" / "valid_minimal"
SCHEMA_PATH = ROOT / "schemas" / "rebalancing_response.schema.json"
INPUT_FILENAMES = (
    "portfolio_state.json",
    "market_data.json",
    "user_objective.json",
    "calculation_config.json",
)
NOW = datetime(2026, 11, 27, 21, 0, tzinfo=UTC)
ANALYSIS_SECTIONS = (
    "pre_post_metrics",
    "sector_exposures_pre_post",
    "factor_exposures",
    "realized_gain_loss_summary",
    "constraint_compliance_check",
    "execution_notes",
)


def _documents() -> dict[str, Any]:
    return {
        name: json.loads((EXAMPLES_DIR / name).read_text(encoding="utf-8"))
        for name in INPUT_FILENAMES
    }


def _run(documents: dict[str, Any], directory: Path) -> dict[str, Any]:
    paths = []
    for name in INPUT_FILENAMES:
        path = directory / name
        path.write_text(json.dumps(documents[name]), encoding="utf-8")
        paths.append(path)
    response: dict[str, Any] = json.loads(run_from_files(*paths, now=NOW))
    return response


def _validate(response: object) -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    errors = list(
        Draft202012Validator(schema, format_checker=FormatChecker()).iter_errors(
            response
        )
    )
    assert not errors, f"response violates the schema: {errors}"


def test_the_assembled_ok_response_carries_every_section(tmp_path: Path) -> None:
    response = _run(_documents(), tmp_path)

    _validate(response)
    assert response["status"] == "OK"
    for section in ANALYSIS_SECTIONS:
        assert response[section] is not None, section
    assert set(response["pre_post_metrics"]) == {
        "expected_return",
        "volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown_estimate",
        "tracking_error_vs_benchmark",
        "beta",
        "concentration_risk",
    }
    assert set(response["factor_exposures"]) == {
        "growth",
        "value",
        "momentum",
        "quality",
        "low_volatility",
        "size",
    }


def test_partial_data_nulls_only_the_figure_not_the_section(tmp_path: Path) -> None:
    documents = _documents()
    documents["market_data.json"].pop("return_series")

    response = _run(documents, tmp_path)

    _validate(response)
    assert response["status"] == "OK"
    for section in ANALYSIS_SECTIONS:
        assert response[section] is not None, section
    sortino = response["pre_post_metrics"]["sortino_ratio"]
    assert sortino["pre"] is None
    assert sortino["post"] is None
    assert sortino["delta"] is None
    assert "null" in sortino["method"]
    codes = [warning["code"] for warning in response["warnings"]]
    assert codes.count("MISSING_RETURN_SERIES") == 1


def test_published_warnings_are_canonically_ordered(tmp_path: Path) -> None:
    documents = _documents()
    documents["market_data.json"].pop("return_series")
    documents["portfolio_state.json"].pop("benchmark")
    # Two independent absences produce at least two warnings; insert a position
    # mismatch too so the order is not merely alphabetical by accident.
    documents["portfolio_state.json"]["positions"][0]["reported_weight"] = 0.9

    response = _run(documents, tmp_path)

    _validate(response)
    warnings = [
        Diagnostic(
            code=ErrorCode(item["code"]),
            message=item["message"],
            field_path=item["field_path"],
        )
        for item in response["warnings"]
    ]
    assert len(warnings) >= 2
    assert [item.code.value for item in warnings] == sorted(
        item.code.value for item in warnings
    )
    assert tuple(warnings) == canonical_diagnostics(warnings)


def test_the_ok_assembler_requires_every_analysis_section(tmp_path: Path) -> None:
    report = ComplianceReport(
        checks=(
            Check(
                constraint_id="C1",
                description="MAX_POSITION_WEIGHT on AAA at most 0.50",
                result="PASS",
                post_trade_value=None,
                limit=None,
                buffer=None,
                unit=ConstraintUnit.DECIMAL,
                evidence="fixture",
            ),
        )
    )
    rounding = Rounding(money_decimals=2, weight_decimals=6, metric_decimals=6)
    with pytest.raises(TypeError):
        build_ok_response(  # type: ignore[call-arg]
            trades=(),
            report=report,
            data_timestamp=NOW,
            assumptions=(),
            warnings=(),
            rounding=rounding,
            objective="MAXIMIZE_SHARPE",
        )


def test_an_ok_envelope_cannot_be_assembled_when_a_check_failed() -> None:
    report = ComplianceReport(
        checks=(
            Check(
                constraint_id="C1",
                description="MAX_POSITION_WEIGHT on AAA at most 0.50",
                result="FAIL",
                post_trade_value=None,
                limit=None,
                buffer=None,
                unit=ConstraintUnit.DECIMAL,
                evidence="fixture",
            ),
        )
    )
    rounding = Rounding(money_decimals=2, weight_decimals=6, metric_decimals=6)
    with pytest.raises(ValueError, match="every constraint"):
        build_ok_response(
            trades=(),
            report=report,
            data_timestamp=NOW,
            assumptions=(),
            warnings=(),
            rounding=rounding,
            analysis=None,  # type: ignore[arg-type]
            gains=None,  # type: ignore[arg-type]
            execution=None,  # type: ignore[arg-type]
            objective="MAXIMIZE_SHARPE",
        )
