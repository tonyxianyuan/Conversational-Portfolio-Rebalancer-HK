"""End-to-end fixture outcomes match the table in examples/README.md.

Each of the four shipped synthetic input sets is run through the public file
entry point and through the CLI. Every response is validated against the
published response schema; a non-OK response never carries proposed trades,
a compliance check, or analysis objects.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from portfolio_rebalancer.api import main, run_from_files

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / "examples"
SCHEMA_PATH = ROOT / "schemas" / "rebalancing_response.schema.json"
INPUT_FILENAMES = (
    "portfolio_state.json",
    "market_data.json",
    "user_objective.json",
    "calculation_config.json",
)
NOW = datetime(2026, 11, 27, 21, 0, tzinfo=UTC)
EXPECTED_STATUS = {
    "valid_minimal": "OK",
    "invalid_input": "INPUT_ERROR",
    "infeasible_constraints": "INFEASIBLE",
    "insufficient_data": "DATA_INSUFFICIENT",
}
ANALYSIS_SECTIONS = (
    "pre_post_metrics",
    "sector_exposures_pre_post",
    "factor_exposures",
    "realized_gain_loss_summary",
    "constraint_compliance_check",
    "execution_notes",
)


def _paths(fixture: str) -> tuple[Path, Path, Path, Path]:
    return tuple(  # type: ignore[return-value]
        EXAMPLES_DIR / fixture / name for name in INPUT_FILENAMES
    )


def _validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return Draft202012Validator(schema, format_checker=FormatChecker())


def _live(fixture: str) -> dict[str, Any]:
    response: dict[str, Any] = json.loads(run_from_files(*_paths(fixture), now=NOW))
    errors = list(_validator().iter_errors(response))
    assert not errors, f"{fixture} response violates the schema: {errors}"
    return response


def test_readme_lists_the_four_fixture_expectations() -> None:
    readme = (EXAMPLES_DIR / "README.md").read_text(encoding="utf-8")
    for fixture, status in EXPECTED_STATUS.items():
        assert f"`{fixture}/`" in readme
        assert f"`{status}`" in readme


@pytest.mark.parametrize(
    ("fixture", "expected"),
    sorted(EXPECTED_STATUS.items()),
    ids=[name for name, _ in sorted(EXPECTED_STATUS.items())],
)
def test_fixture_returns_the_documented_status(fixture: str, expected: str) -> None:
    response = _live(fixture)

    assert response["status"] == expected


def test_valid_minimal_is_a_complete_rechecked_proposal() -> None:
    response = _live("valid_minimal")

    assert response["status"] == "OK"
    assert response["errors"] is None
    assert response["warnings"] == []
    assert response["constraint_relaxation_proposal"] is None
    assert response["data_timestamp"] == "2026-11-27T21:00:00Z"
    assert response["proposed_trades"], "an OK response proposes at least one trade"
    for section in ANALYSIS_SECTIONS:
        assert response[section] is not None, section
    assert len(response["pre_post_metrics"]) == 8
    assert len(response["factor_exposures"]) == 6
    compliance = response["constraint_compliance_check"]
    assert compliance["all_satisfied"] is True
    assert compliance["rechecked_after_rounding"] is True
    assert {check["result"] for check in compliance["checks"]} == {"PASS"}
    assert response["execution_notes"]["human_review_required"] is True
    assert response["realized_gain_loss_summary"]["taxes_applicable"] is False


def test_invalid_input_stops_at_the_boundary() -> None:
    response = _live("invalid_input")

    assert response["status"] == "INPUT_ERROR"
    assert response["data_timestamp"] is None
    assert response["proposed_trades"] == []
    assert {error["field_path"] for error in response["errors"]} == {
        "base_currency",
        "positions[0].shares",
    }
    assert response["constraint_relaxation_proposal"] is None
    for section in ANALYSIS_SECTIONS:
        assert response[section] is None, section


def test_infeasible_constraints_propose_a_relaxation_not_trades() -> None:
    response = _live("infeasible_constraints")

    assert response["status"] == "INFEASIBLE"
    assert response["proposed_trades"] == []
    assert response["constraint_compliance_check"] is None
    assert response["errors"], "the contradiction is explained"
    proposal = response["constraint_relaxation_proposal"]
    assert proposal is not None
    assert proposal["requires_user_approval"] is True
    assert proposal["relaxations"], "a relaxation proposal names the change"
    assert proposal["infeasible_constraint_ids"]


def test_insufficient_data_stops_before_any_trade() -> None:
    response = _live("insufficient_data")

    assert response["status"] == "DATA_INSUFFICIENT"
    assert response["proposed_trades"] == []
    assert response["constraint_compliance_check"] is None
    assert response["constraint_relaxation_proposal"] is None
    assert [error["code"] for error in response["errors"]] == ["MISSING_VOLATILITY"]
    assert response["data_timestamp"] == "2026-11-27T21:00:00Z"


@pytest.mark.parametrize("fixture", sorted(EXPECTED_STATUS))
def test_the_cli_emits_a_valid_response_for_every_fixture(
    fixture: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main([str(path) for path in _paths(fixture)])
    captured = capsys.readouterr()

    assert exit_code == 0
    response = json.loads(captured.out)
    assert response["status"] == EXPECTED_STATUS[fixture]
    assert not list(_validator().iter_errors(response))
    if EXPECTED_STATUS[fixture] != "OK":
        assert response["proposed_trades"] == []
    # stdout is pure JSON; at least one structured log line goes to stderr.
    assert json.loads(captured.out) == response
    assert captured.err.strip()
    for line in captured.err.splitlines():
        assert json.loads(line)["request_id"].startswith("req_")
