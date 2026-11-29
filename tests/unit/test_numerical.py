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
    Asset,
    CorrelationMatrix90d,
    NumericalTolerances,
    PipelineFailure,
)
from portfolio_rebalancer.numerical import (
    CorrelationArray,
    CovarianceResult,
    PSDReport,
    build_covariance,
    check_psd,
    validate_correlation,
)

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


def correlation_array(values: list[list[float]]) -> CorrelationArray:
    size = len(values)
    return CorrelationArray(
        tickers=tuple(f"T{index}" for index in range(size)),
        values=np.asarray(values, dtype=np.float64),
    )


def as_report(outcome: object) -> PSDReport:
    assert isinstance(outcome, PSDReport), outcome
    return outcome


def test_indefinite_matrix_is_rejected_with_its_smallest_eigenvalue() -> None:
    # det = 1 - 3(0.81) + 2(0.9 * 0.9 * -0.9) < 0, so one eigenvalue is clearly
    # negative.
    matrix = correlation_array(
        [
            [1.0, 0.9, 0.9],
            [0.9, 1.0, -0.9],
            [0.9, -0.9, 1.0],
        ]
    )

    failure = as_failure(check_psd(matrix, 1e-10))

    assert failure.status == "NUMERICAL_ERROR"
    assert [error.code for error in failure.diagnostics] == ["MATRIX_NOT_PSD"]
    assert "eigenvalue" in failure.diagnostics[0].message


def test_a_negative_eigenvalue_inside_the_tolerance_is_accepted() -> None:
    # det = -2e-12 around a trace of 2, so the smallest eigenvalue is about
    # -1e-12: negative, but well inside the 1e-10 tolerance.
    matrix = correlation_array([[1.0, 1.0], [1.0, 1.0 - 2e-12]])

    report = as_report(check_psd(matrix, 1e-10))

    assert report.min_eigenvalue < 0
    assert report.min_eigenvalue > -1e-10
    assert report.min_eigenvalue == pytest.approx(-1e-12, rel=0.2)


def test_the_fixture_matrix_passes_the_psd_gate() -> None:
    array = as_array(validate_correlation(matrix_with(), TOLERANCES))

    report = as_report(check_psd(array, 1e-10))

    assert report.min_eigenvalue > 0


def asset(ticker: str, volatility: float | None) -> Asset:
    return Asset(
        ticker=ticker,
        price_hkd=100.0,
        beta=1.0,
        sector="Technology",
        board_lot_size=100,
        volatility_annual=volatility,
    )


def test_covariance_matches_the_hand_computation() -> None:
    matrix = correlation_array([[1.0, 0.5], [0.5, 1.0]])
    assets = [asset("T0", 0.2), asset("T1", 0.3)]

    result = build_covariance(matrix, assets, ("T0", "T1"))
    assert isinstance(result, CovarianceResult), result

    assert result.values[0, 0] == pytest.approx(0.04)
    assert result.values[0, 1] == pytest.approx(0.03)
    assert result.values[1, 0] == pytest.approx(0.03)
    assert result.values[1, 1] == pytest.approx(0.09)
    assert result.report.n_assets == 2
    assert result.report.max_off_diagonal_correlation == pytest.approx(0.5)


def test_missing_volatility_lists_every_affected_ticker() -> None:
    matrix = correlation_array(
        [[1.0, 0.5, 0.2], [0.5, 1.0, 0.1], [0.2, 0.1, 1.0]]
    )

    failure = as_failure(
        build_covariance(
            matrix,
            [asset("T0", 0.2), asset("T1", None), asset("T2", None)],
            ("T0", "T1", "T2"),
        )
    )

    assert failure.status == "DATA_INSUFFICIENT"
    assert [error.code for error in failure.diagnostics] == ["MISSING_VOLATILITY"]
    message = failure.diagnostics[0].message
    assert "T1" in message and "T2" in message


def array_with(tickers: list[str], values: list[list[float]]) -> CorrelationArray:
    return CorrelationArray(
        tickers=tuple(tickers),
        values=np.asarray(values, dtype=np.float64),
    )


def test_permuted_matrix_is_reordered_to_the_universe() -> None:
    # The matrix lists CCC first; the universe is alphabetical.
    matrix = array_with(
        ["CCC", "AAA", "BBB"],
        [
            [1.0, 0.30, 0.20],
            [0.30, 1.0, 0.25],
            [0.20, 0.25, 1.0],
        ],
    )
    assets = [asset("AAA", 0.2), asset("BBB", 0.3), asset("CCC", 0.4)]

    result = build_covariance(matrix, assets, ("AAA", "BBB", "CCC"))
    assert isinstance(result, CovarianceResult), result

    assert result.tickers == ("AAA", "BBB", "CCC")
    # Variances sit on the diagonal in universe order.
    assert result.values[0, 0] == pytest.approx(0.04)
    assert result.values[1, 1] == pytest.approx(0.09)
    assert result.values[2, 2] == pytest.approx(0.16)
    # AAA-CCC correlation is 0.30 both before and after the reorder.
    assert result.values[0, 2] == pytest.approx(0.30 * 0.2 * 0.4)
    assert result.report.max_off_diagonal_correlation == pytest.approx(0.30)


def test_matrix_missing_a_universe_ticker_is_rejected() -> None:
    matrix = array_with(["AAA", "BBB"], [[1.0, 0.2], [0.2, 1.0]])

    failure = as_failure(
        build_covariance(
            matrix,
            [asset("AAA", 0.2), asset("BBB", 0.3), asset("CCC", 0.4)],
            ("AAA", "BBB", "CCC"),
        )
    )

    assert failure.status == "DATA_INSUFFICIENT"
    assert [error.code for error in failure.diagnostics] == [
        "CORRELATION_UNIVERSE_MISMATCH"
    ]
    assert "missing from the matrix: CCC" in failure.diagnostics[0].message


def test_matrix_with_a_ticker_outside_the_universe_is_rejected() -> None:
    matrix = array_with(
        ["AAA", "BBB", "ZZZ"],
        [[1.0, 0.2, 0.1], [0.2, 1.0, 0.1], [0.1, 0.1, 1.0]],
    )

    failure = as_failure(
        build_covariance(
            matrix,
            [asset("AAA", 0.2), asset("BBB", 0.3)],
            ("AAA", "BBB"),
        )
    )

    assert "absent from the universe: ZZZ" in failure.diagnostics[0].message
