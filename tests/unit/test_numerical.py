"""Correlation structure: square, symmetric, unit diagonal.

The probes start from the valid fixture and change exactly one property, so a
failure always points at that property rather than at the fixture.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from portfolio_rebalancer.models import (
    CorrelationMatrix90d,
    NumericalTolerances,
    PipelineFailure,
)
from portfolio_rebalancer.numerical import CorrelationArray, validate_correlation

ROOT = Path(__file__).resolve().parents[2]
VALID_DIR = ROOT / "examples" / "valid_minimal"

TOLERANCES = NumericalTolerances(weight_sum=1e-8, constraint=1e-8, matrix_psd=1e-10)


def fixture_matrix() -> dict[str, Any]:
    market = json.loads((VALID_DIR / "market_data.json").read_text(encoding="utf-8"))
    matrix: dict[str, Any] = market["correlation_matrix_90d"]
    return matrix


def matrix_with(**overrides: object) -> CorrelationMatrix90d:
    payload = {**fixture_matrix(), **overrides}
    return CorrelationMatrix90d.model_validate_json(json.dumps(payload))


def as_failure(outcome: object) -> PipelineFailure:
    assert isinstance(outcome, PipelineFailure), outcome
    return outcome


def as_array(outcome: object) -> CorrelationArray:
    assert isinstance(outcome, CorrelationArray), outcome
    return outcome


def test_fixture_matrix_is_accepted_in_ticker_order() -> None:
    array = as_array(
        validate_correlation(matrix_with(), TOLERANCES)
    )

    assert array.tickers == ("AAA", "BBB", "CCC")
    assert array.values.shape == (3, 3)
    assert array.values.dtype == np.float64
    assert array.values[0, 1] == pytest.approx(0.25)


def test_non_square_matrix_is_rejected() -> None:
    failure = as_failure(
        validate_correlation(
            matrix_with(values=[[1.0, 0.25, 0.3], [0.25, 1.0, 0.2]]),
            TOLERANCES,
        )
    )

    assert failure.status == "NUMERICAL_ERROR"
    assert [error.code for error in failure.diagnostics] == [
        "INVALID_CORRELATION_MATRIX"
    ]
    assert "square" in failure.diagnostics[0].message


def test_asymmetric_matrix_is_rejected_with_both_values() -> None:
    failure = as_failure(
        validate_correlation(
            matrix_with(
                values=[
                    [1.0, 0.25, 0.3],
                    [0.20, 1.0, 0.2],
                    [0.3, 0.2, 1.0],
                ]
            ),
            TOLERANCES,
        )
    )

    message = failure.diagnostics[0].message
    assert "(0, 1)" in message
    assert "0.25" in message and "0.2" in message


def test_non_unit_diagonal_is_rejected() -> None:
    failure = as_failure(
        validate_correlation(
            matrix_with(
                values=[
                    [0.9, 0.25, 0.3],
                    [0.25, 1.0, 0.2],
                    [0.3, 0.2, 1.0],
                ]
            ),
            TOLERANCES,
        )
    )

    assert "(0, 0)" in failure.diagnostics[0].message


def test_a_diagonal_within_tolerance_is_accepted() -> None:
    array = as_array(
        validate_correlation(
            matrix_with(
                values=[
                    [1.0 - 1e-12, 0.25, 0.3],
                    [0.25, 1.0, 0.2],
                    [0.3, 0.2, 1.0],
                ]
            ),
            TOLERANCES,
        )
    )

    assert array.values.shape == (3, 3)
