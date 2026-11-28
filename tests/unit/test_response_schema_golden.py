"""Golden responses must validate against the public response schema."""

import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker
from jsonschema.validators import validator_for

ROOT = Path(__file__).resolve().parents[2]
GOLDEN_DIR = ROOT / "tests" / "golden"
RESPONSE_SCHEMA_PATH = ROOT / "schemas" / "rebalancing_response.schema.json"

GOLDEN_FILES = ["ok_valid_minimal.json", "infeasible_constraints.json"]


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


def _ok_golden() -> dict[str, Any]:
    path = GOLDEN_DIR / "ok_valid_minimal.json"
    response: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return response


@pytest.mark.parametrize("metric", DEGREE_METRICS + RATIO_METRICS)
def test_golden_metric_units_match_the_contract(metric: str) -> None:
    metrics = _ok_golden()["pre_post_metrics"]
    expected = "RATIO" if metric in RATIO_METRICS else "DECIMAL"

    assert metrics[metric]["unit"] == expected


def test_unknown_metric_unit_is_rejected() -> None:
    response = _ok_golden()
    response["pre_post_metrics"]["expected_return"]["unit"] = "PERCENT"

    errors = list(_validator().iter_errors(response))

    assert errors, "an unknown metric unit must fail response validation"


def test_lower_case_order_sequence_entry_is_rejected() -> None:
    response = _ok_golden()
    response["execution_notes"]["order_sequence"] = ["sell aaa"]

    errors = list(_validator().iter_errors(response))

    assert errors, "order_sequence entries must read '<ACTION> <TICKER>'"


def test_duplicate_order_sequence_entry_is_rejected() -> None:
    response = _ok_golden()
    response["execution_notes"]["order_sequence"] = ["SELL AAA", "SELL AAA"]

    errors = list(_validator().iter_errors(response))

    assert errors, "order_sequence entries must be unique"
