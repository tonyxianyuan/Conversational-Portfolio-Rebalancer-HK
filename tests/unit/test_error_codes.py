"""The diagnostic code set is closed and every member is wire-legal.

The list below is intentionally a literal duplicate of `ErrorCode`: when a code
is added, this test forces the author to also update `Engineering-Standards.md`
§5 and the response schema, which is exactly the drift this guards against.
"""

import json
import re
from dataclasses import asdict
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.models import Diagnostic
from portfolio_rebalancer.serialization import build_input_error_response

ROOT = Path(__file__).resolve().parents[2]
RESPONSE_SCHEMA_PATH = ROOT / "schemas" / "rebalancing_response.schema.json"

CODE_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]*$")

DOCUMENTED_CODES = {
    "REQUIRED_FIELD_MISSING",
    "UNEXPECTED_FIELD",
    "INVALID_FIELD_TYPE",
    "FIELD_VALUE_OUT_OF_RANGE",
    "FIELD_SIZE_LIMIT_EXCEEDED",
    "INVALID_FIELD_FORMAT",
    "INVALID_FIELD_VALUE",
    "INVALID_JSON",
    "INVALID_JSON_DOCUMENT",
    "FILE_READ_ERROR",
    "INPUT_TOO_LARGE",
    "SOFT_CONSTRAINT_UNSUPPORTED",
    "INVALID_CONSTRAINT_SHAPE",
    "BENCHMARK_UNKNOWN_TICKER",
    "BENCHMARK_WEIGHT_SUM_INVALID",
    "BENCHMARK_SECTOR_MISMATCH",
    "INVALID_CLOCK",
    "TIMESTAMP_SKEW",
    "STALE_DATA",
    "REPORTED_WEIGHT_MISMATCH",
    "ZERO_NAV",
    "BUDGET_IDENTITY_VIOLATED",
    "MISSING_BENCHMARK",
    "MISSING_FACTOR_EXPOSURE",
    "CONSTRAINTS_INFEASIBLE",
    "INVALID_CORRELATION_MATRIX",
    "MATRIX_NOT_PSD",
    "MISSING_VOLATILITY",
    "MISSING_EXPECTED_RETURN",
    "MISSING_COST_LOT",
    "CHECK_NOT_RECHECKABLE",
    "CORRELATION_UNIVERSE_MISMATCH",
    "MISSING_RETURN_SERIES",
    "ZERO_DENOMINATOR",
    "METRIC_NOT_FINITE",
    "OPTIMIZATION_FAILED",
    "SOLVER_RESULT_INVALID",
    "DUPLICATE_TICKER",
    "UNKNOWN_TICKER",
    "CONSTRAINT_SELF_CONTRADICTION",
    "COST_LOT_QUANTITY_MISMATCH",
    "COST_LOT_ACQUISITION_DATE",
    "UNSUPPORTED_PHRASE",
    "AMBIGUOUS_PHRASE",
    "CONSTRAINT_TEXT_MISMATCH",
    "MALFORMED_RANGE",
    "CONTRACT_SCHEMA_ERROR",
    "OUTPUT_VALIDATION_FAILED",
}


def test_code_set_is_exactly_the_documented_one() -> None:
    assert {str(code) for code in ErrorCode} == DOCUMENTED_CODES


@pytest.mark.parametrize("code", list(ErrorCode), ids=[str(code) for code in ErrorCode])
def test_every_code_matches_the_wire_pattern(code: ErrorCode) -> None:
    assert CODE_PATTERN.fullmatch(code)


def test_diagnostic_serialises_to_its_plain_string() -> None:
    diagnostic = Diagnostic(
        code=ErrorCode.INPUT_TOO_LARGE,
        message="document exceeds the input limit",
        field_path=None,
    )

    assert asdict(diagnostic)["code"] == "INPUT_TOO_LARGE"
    assert json.dumps(asdict(diagnostic)) == (
        '{"code": "INPUT_TOO_LARGE", "message": "document exceeds the input '
        'limit", "field_path": null}'
    )


def test_response_schema_rejects_a_free_form_code() -> None:
    schema = json.loads(RESPONSE_SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, format_checker=FormatChecker())

    response = build_input_error_response(
        [
            Diagnostic(
                code=ErrorCode.INVALID_FIELD_VALUE,
                message="base_currency must be HKD",
                field_path="base_currency",
            )
        ]
    )
    assert not list(validator.iter_errors(response))

    response["errors"][0]["code"] = "not-a-code"  # type: ignore[index]
    assert list(validator.iter_errors(response))
