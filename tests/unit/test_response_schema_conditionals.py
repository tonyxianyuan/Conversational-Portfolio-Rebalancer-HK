"""The response schema enforces the status conditionals of Agent.md §4.

The base properties say what shape each field has whenever it appears; these
conditionals say which combinations are legal for each status. A response that
breaks one of these rules is a contract violation, not a stylistic difference,
so each mutation below must be rejected.
"""

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = ROOT / "schemas" / "rebalancing_response.schema.json"
GOLDEN_DIR = ROOT / "tests" / "golden"


def _validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    return Draft202012Validator(schema, format_checker=FormatChecker())


def _errors(response: object) -> list[str]:
    return [
        f"{list(error.absolute_path)}: {error.message}"
        for error in _validator().iter_errors(response)
    ]


def _load(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        (GOLDEN_DIR / name).read_text(encoding="utf-8")
    )
    return data


def _ok() -> dict[str, Any]:
    return copy.deepcopy(_load("documented_response_exemplar.json"))


def _infeasible() -> dict[str, Any]:
    return copy.deepcopy(_load("infeasible_constraints.json"))


def _failure(status: str) -> dict[str, Any]:
    """A minimal non-OK response shaped like the live failure builders emit."""

    response = _infeasible()
    response["status"] = status
    response["constraint_relaxation_proposal"] = None
    return response


@pytest.mark.parametrize(
    "name",
    [
        "ok_valid_minimal.json",
        "documented_response_exemplar.json",
        "infeasible_constraints.json",
    ],
)
def test_goldens_satisfy_the_conditionals(name: str) -> None:
    assert not _errors(_load(name)), name


def test_ok_with_errors_is_rejected() -> None:
    response = _ok()
    response["errors"] = [
        {"code": "INVALID_FIELD_VALUE", "message": "x", "field_path": None}
    ]
    assert _errors(response)


def test_ok_with_a_relaxation_proposal_is_rejected() -> None:
    response = _ok()
    response["constraint_relaxation_proposal"] = _infeasible()[
        "constraint_relaxation_proposal"
    ]
    errors = _errors(response)
    assert errors
    assert all("constraint_relaxation_proposal" in error for error in errors)


@pytest.mark.parametrize(
    "field",
    [
        "pre_post_metrics",
        "sector_exposures_pre_post",
        "factor_exposures",
        "realized_gain_loss_summary",
        "constraint_compliance_check",
        "execution_notes",
    ],
)
def test_ok_cannot_publish_a_null_analysis_section(field: str) -> None:
    response = _ok()
    response[field] = None
    assert _errors(response)


def test_ok_with_null_timestamp_is_rejected() -> None:
    response = _ok()
    response["data_timestamp"] = None
    assert _errors(response)


def test_ok_with_unsatisfied_compliance_is_rejected() -> None:
    response = _ok()
    response["constraint_compliance_check"]["all_satisfied"] = False
    assert _errors(response)


def test_ok_with_unrechecked_compliance_is_rejected() -> None:
    response = _ok()
    response["constraint_compliance_check"]["rechecked_after_rounding"] = False
    assert _errors(response)


def test_ok_without_a_stated_constraint_may_publish_no_checks() -> None:
    response = _ok()
    response["constraint_compliance_check"]["checks"] = []
    assert not _errors(response)


@pytest.mark.parametrize("result", ["FAIL", "UNKNOWN"])
def test_ok_with_a_check_that_did_not_pass_is_rejected(result: str) -> None:
    response = _ok()
    response["constraint_compliance_check"]["checks"][0]["result"] = result
    assert _errors(response)


def test_ok_with_a_check_not_rechecked_after_rounding_is_rejected() -> None:
    response = _ok()
    response["constraint_compliance_check"]["checks"][0][
        "rechecked_after_rounding"
    ] = False
    assert _errors(response)


def test_ok_without_human_review_is_rejected() -> None:
    response = _ok()
    response["execution_notes"]["human_review_required"] = False
    assert _errors(response)


@pytest.mark.parametrize(
    "status",
    [
        "INPUT_ERROR",
        "INFEASIBLE",
        "DATA_INSUFFICIENT",
        "OPTIMIZATION_FAILED",
        "NUMERICAL_ERROR",
        "OUTPUT_VALIDATION_FAILED",
    ],
)
def test_a_non_ok_response_cannot_carry_trades(status: str) -> None:
    response = _failure(status)
    response["proposed_trades"] = _ok()["proposed_trades"]
    assert _errors(response)


@pytest.mark.parametrize(
    "status",
    [
        "INPUT_ERROR",
        "INFEASIBLE",
        "DATA_INSUFFICIENT",
        "OPTIMIZATION_FAILED",
        "NUMERICAL_ERROR",
        "OUTPUT_VALIDATION_FAILED",
    ],
)
def test_a_non_ok_response_cannot_carry_a_compliance_check(status: str) -> None:
    response = _failure(status)
    response["constraint_compliance_check"] = _ok()[
        "constraint_compliance_check"
    ]
    assert _errors(response)


@pytest.mark.parametrize(
    "status",
    [
        "INPUT_ERROR",
        "INFEASIBLE",
        "DATA_INSUFFICIENT",
        "OPTIMIZATION_FAILED",
        "NUMERICAL_ERROR",
        "OUTPUT_VALIDATION_FAILED",
    ],
)
def test_a_non_ok_response_cannot_carry_analysis_objects(status: str) -> None:
    response = _failure(status)
    response["pre_post_metrics"] = _ok()["pre_post_metrics"]
    assert _errors(response)


@pytest.mark.parametrize(
    "status",
    [
        "INPUT_ERROR",
        "DATA_INSUFFICIENT",
        "OPTIMIZATION_FAILED",
        "NUMERICAL_ERROR",
        "OUTPUT_VALIDATION_FAILED",
    ],
)
def test_errors_are_required_for_every_non_ok_status_except_infeasible(
    status: str,
) -> None:
    response = _failure(status)
    response["errors"] = None
    assert _errors(response)

    response["errors"] = []
    assert _errors(response)


def test_an_infeasible_response_without_errors_may_still_be_explained() -> None:
    # Agent.md §4 exempts an adequately explained INFEASIBLE from carrying
    # `errors`; the required relaxation proposal is what makes it explained.
    response = _infeasible()
    response["errors"] = None
    assert not _errors(response)


def test_infeasible_requires_a_relaxation_proposal() -> None:
    response = _infeasible()
    response["constraint_relaxation_proposal"] = None
    assert _errors(response)


def test_infeasible_proposal_cannot_waive_user_approval() -> None:
    response = _infeasible()
    response["constraint_relaxation_proposal"]["requires_user_approval"] = False
    assert _errors(response)


@pytest.mark.parametrize(
    "status",
    [
        "INPUT_ERROR",
        "DATA_INSUFFICIENT",
        "OPTIMIZATION_FAILED",
        "NUMERICAL_ERROR",
        "OUTPUT_VALIDATION_FAILED",
    ],
)
def test_only_infeasible_carries_a_relaxation_proposal(status: str) -> None:
    response = _failure(status)
    response["constraint_relaxation_proposal"] = _infeasible()[
        "constraint_relaxation_proposal"
    ]
    assert _errors(response)


@pytest.mark.parametrize(
    "status",
    ["INFEASIBLE", "DATA_INSUFFICIENT", "OPTIMIZATION_FAILED", "NUMERICAL_ERROR"],
)
def test_a_failure_after_validation_carries_the_data_timestamp(status: str) -> None:
    response = _failure(status)
    response["data_timestamp"] = None
    assert _errors(response)


def test_input_error_may_have_no_timestamp() -> None:
    response = _failure("INPUT_ERROR")
    response["data_timestamp"] = None
    assert not _errors(response)


def test_output_validation_failed_may_have_no_timestamp() -> None:
    response = _failure("OUTPUT_VALIDATION_FAILED")
    response["data_timestamp"] = None
    assert not _errors(response)
