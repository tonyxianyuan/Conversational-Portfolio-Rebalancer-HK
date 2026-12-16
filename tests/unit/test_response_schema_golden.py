"""Golden responses must validate against the public response schema.

Two different files answer two different questions. ``ok_valid_minimal.json`` is
the live response for the shipped fixture and is pinned to the pipeline, so it
moves whenever the pipeline does. ``documented_response_exemplar.json`` is the
hand-written illustration of the full response form: it is the only place where a
shape the shipped fixture does not produce — a complete relaxation proposal, an
order list with a price — can be exercised against the schema, and keeping it
separate stops the schema tests from quietly becoming tests of the pipeline.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.validators import validator_for

from portfolio_rebalancer.api import run_from_files

ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = ROOT / "tests" / "golden"
RESPONSE_SCHEMA_PATH = ROOT / "schemas" / "rebalancing_response.schema.json"

GOLDEN_FILES = [
    "ok_valid_minimal.json",
    "documented_response_exemplar.json",
    "infeasible_constraints.json",
    "input_error_invalid_input.json",
    "data_insufficient_insufficient_data.json",
]
LIVE_GOLDENS = (
    ("valid_minimal", "ok_valid_minimal.json"),
    ("infeasible_constraints", "infeasible_constraints.json"),
    ("invalid_input", "input_error_invalid_input.json"),
    ("insufficient_data", "data_insufficient_insufficient_data.json"),
)
EXAMPLES_DIR = ROOT / "examples"
INPUT_FILENAMES = (
    "portfolio_state.json",
    "market_data.json",
    "user_objective.json",
    "calculation_config.json",
)


def _load_response_schema() -> dict[str, object]:
    return json.loads(RESPONSE_SCHEMA_PATH.read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def _validator() -> Draft202012Validator:
    schema = _load_response_schema()
    validator_for(schema).check_schema(schema)
    return Draft202012Validator(schema, format_checker=FormatChecker())


@pytest.mark.parametrize("filename", GOLDEN_FILES)
def test_golden_response_validates(filename: str) -> None:
    response = json.loads((GOLDEN_DIR / filename).read_text(encoding="utf-8"))
    errors = list(_validator().iter_errors(response))
    assert not errors, f"{filename} failed response schema validation: {errors}"


def test_ok_golden_shape() -> None:
    path = GOLDEN_DIR / "ok_valid_minimal.json"
    response = json.loads(path.read_text(encoding="utf-8"))
    assert response["status"] == "OK"
    assert response["proposed_trades"], "OK golden must propose at least one trade"
    assert response["constraint_relaxation_proposal"] is None
    assert response["errors"] is None
    check = response["constraint_compliance_check"]
    assert check["all_satisfied"] is True
    assert check["rechecked_after_rounding"] is True


def test_infeasible_golden_shape() -> None:
    path = GOLDEN_DIR / "infeasible_constraints.json"
    response = json.loads(path.read_text(encoding="utf-8"))
    assert response["status"] == "INFEASIBLE"
    assert response["proposed_trades"] == []
    proposal = response["constraint_relaxation_proposal"]
    assert proposal is not None
    assert proposal["requires_user_approval"] is True
    assert proposal["minimum_relaxation_basis"]


DEGREE_METRICS = (
    "expected_return",
    "volatility",
    "tracking_error_vs_benchmark",
    "max_drawdown_estimate",
    "concentration_risk",
)
RATIO_METRICS = ("sharpe_ratio", "sortino_ratio", "beta")


def _exemplar() -> dict[str, Any]:
    path = GOLDEN_DIR / "documented_response_exemplar.json"
    response: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return response


@pytest.mark.parametrize("metric", DEGREE_METRICS + RATIO_METRICS)
def test_golden_metric_units_match_the_contract(metric: str) -> None:
    metrics = _exemplar()["pre_post_metrics"]
    expected = "RATIO" if metric in RATIO_METRICS else "DECIMAL"

    assert metrics[metric]["unit"] == expected


def test_unknown_metric_unit_is_rejected() -> None:
    response = _exemplar()
    response["pre_post_metrics"]["expected_return"]["unit"] = "PERCENT"

    errors = list(_validator().iter_errors(response))

    assert errors, "an unknown metric unit must fail response validation"


def test_lower_case_order_sequence_entry_is_rejected() -> None:
    response = _exemplar()
    response["execution_notes"]["order_sequence"] = ["sell aaa"]

    errors = list(_validator().iter_errors(response))

    assert errors, "order_sequence entries must read '<ACTION> <TICKER>'"


def test_duplicate_order_sequence_entry_is_rejected() -> None:
    response = _exemplar()
    response["execution_notes"]["order_sequence"] = ["SELL AAA", "SELL AAA"]

    errors = list(_validator().iter_errors(response))

    assert errors, "order_sequence entries must be unique"


def test_input_error_golden_shape() -> None:
    response = json.loads(
        (GOLDEN_DIR / "input_error_invalid_input.json").read_text(encoding="utf-8")
    )
    assert response["status"] == "INPUT_ERROR"
    assert response["data_timestamp"] is None
    assert response["proposed_trades"] == []
    assert response["constraint_relaxation_proposal"] is None
    assert {error["field_path"] for error in response["errors"]} == {
        "positions[0].shares",
        "base_currency",
    }


def test_data_insufficient_golden_shape() -> None:
    response = json.loads(
        (GOLDEN_DIR / "data_insufficient_insufficient_data.json").read_text(
            encoding="utf-8"
        )
    )
    assert response["status"] == "DATA_INSUFFICIENT"
    assert response["data_timestamp"] == "2026-11-27T21:00:00Z"
    assert response["proposed_trades"] == []
    assert response["constraint_compliance_check"] is None
    assert [error["code"] for error in response["errors"]] == ["MISSING_VOLATILITY"]


@pytest.mark.parametrize(
    ("fixture", "golden_name"), LIVE_GOLDENS, ids=[item[0] for item in LIVE_GOLDENS]
)
def test_the_live_response_matches_the_golden(fixture: str, golden_name: str) -> None:
    """Generated goldens are pinned to the pipeline, so drift is deliberate."""

    paths = tuple(EXAMPLES_DIR / fixture / name for name in INPUT_FILENAMES)
    live = json.loads(
        run_from_files(*paths, now=datetime(2026, 11, 27, 21, 0, tzinfo=UTC))
    )
    golden = json.loads(
        (GOLDEN_DIR / golden_name).read_text(encoding="utf-8")
    )

    assert live == golden
