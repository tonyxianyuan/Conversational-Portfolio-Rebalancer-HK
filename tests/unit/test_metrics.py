"""Pre/post metrics: the five core figures, by hand, sign by sign.

Every expected value below is calculated in the test from a covariance written
out entry by entry, so a wrong alignment or a missing annualisation shows up as a
number rather than as a self-confirming round trip.
"""

import numpy as np
import pytest

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.metrics import (
    Book,
    MetricInputs,
    compare,
)

# Two assets: annual volatilities 0.20 and 0.10, correlation 0.50.
# cov = [[0.20*0.20, 0.50*0.20*0.10], [0.50*0.20*0.10, 0.10*0.10]]
COVARIANCE = np.array([[0.04, 0.01], [0.01, 0.01]], dtype=np.float64)
TOLERANCE = 1e-8


def _inputs(
    *,
    expected_returns: tuple[float | None, ...] = (0.10, 0.08),
    covariance: np.ndarray | None = COVARIANCE,
    benchmark: tuple[float, ...] | None = (0.5, 0.5),
) -> MetricInputs:
    return MetricInputs(
        tickers=("AAA", "BBB"),
        expected_returns=expected_returns,
        betas=(1.2, 0.8),
        covariance=covariance,
        benchmark=benchmark,
        risk_free_rate_annual=0.03,
        tolerance=TOLERANCE,
    )


def _book(asset_weights: tuple[float, float], cash: float = 0.0) -> Book:
    return Book(tickers=("AAA", "BBB"), asset_weights=asset_weights, cash_weight=cash)


def test_expected_return_is_the_weighted_supplied_return() -> None:
    report = compare(_book((0.6, 0.4)), _book((0.5, 0.3), cash=0.2), _inputs())

    # 0.6*0.10 + 0.4*0.08 = 0.092; 0.5*0.10 + 0.3*0.08 = 0.074.
    assert report.value("expected_return").pre == pytest.approx(0.092)
    assert report.value("expected_return").post == pytest.approx(0.074)
    assert report.value("expected_return").delta == pytest.approx(-0.018)
    assert report.value("expected_return").unit == "DECIMAL"
    assert report.diagnostics == ()


def test_volatility_is_the_quadratic_form_of_the_book_weights() -> None:
    report = compare(_book((0.6, 0.4)), _book((0.5, 0.3), cash=0.2), _inputs())

    # 0.36*0.04 + 2*0.6*0.4*0.01 + 0.16*0.01 = 0.0208; cash carries no variance.
    assert report.value("volatility").pre == pytest.approx(0.0208**0.5)
    # 0.25*0.04 + 2*0.5*0.3*0.01 + 0.09*0.01 = 0.0139.
    assert report.value("volatility").post == pytest.approx(0.0139**0.5)
    assert report.value("volatility").delta == pytest.approx(
        0.0139**0.5 - 0.0208**0.5
    )


def test_sharpe_ratio_uses_the_configured_risk_free_rate() -> None:
    report = compare(_book((0.6, 0.4)), _book((0.5, 0.3), cash=0.2), _inputs())

    assert report.value("sharpe_ratio").pre == pytest.approx(0.062 / 0.0208**0.5)
    assert report.value("sharpe_ratio").post == pytest.approx(0.044 / 0.0139**0.5)
    assert report.value("sharpe_ratio").unit == "RATIO"


def test_beta_is_weighted_and_cash_carries_none() -> None:
    report = compare(_book((0.6, 0.4)), _book((0.5, 0.3), cash=0.2), _inputs())

    # 0.6*1.2 + 0.4*0.8 = 1.04, and 0.5*1.2 + 0.3*0.8 = 0.84 for the cash-diluted book.
    assert report.value("beta").pre == pytest.approx(1.04)
    assert report.value("beta").post == pytest.approx(0.84)
    assert report.value("beta").unit == "RATIO"


def test_tracking_error_measures_the_active_weights() -> None:
    report = compare(_book((0.6, 0.4)), _book((0.5, 0.3), cash=0.2), _inputs())

    # active = (0.1, -0.1): 0.01*0.04 - 2*0.01*0.01 + 0.01*0.01 = 0.0003.
    assert report.value("tracking_error_vs_benchmark").pre == pytest.approx(
        0.0003**0.5
    )
    # active = (0.0, -0.2): 0.04*0.01 = 0.0004.
    assert report.value("tracking_error_vs_benchmark").post == pytest.approx(0.02)


def test_a_zero_weight_asset_does_not_need_an_expected_return() -> None:
    inputs = _inputs(expected_returns=(0.10, None))

    report = compare(_book((1.0, 0.0)), _book((1.0, 0.0)), inputs)

    assert report.value("expected_return").pre == pytest.approx(0.10)
    assert report.diagnostics == ()


def test_a_held_asset_without_an_expected_return_makes_it_unavailable() -> None:
    inputs = _inputs(expected_returns=(0.10, None))

    report = compare(_book((0.6, 0.4)), _book((0.6, 0.4)), inputs)

    expected = report.value("expected_return")
    assert expected.pre is None
    assert expected.post is None
    assert expected.delta is None
    assert "null" in expected.method
    # One condition, reported once even though two metrics depend on it.
    assert [code.code for code in report.diagnostics] == [
        ErrorCode.MISSING_EXPECTED_RETURN
    ]


def test_no_covariance_leaves_risk_and_sharpe_null_with_one_reason() -> None:
    report = compare(
        _book((0.6, 0.4)),
        _book((0.6, 0.4)),
        _inputs(expected_returns=(0.10, 0.08), covariance=None),
    )

    for name in ("volatility", "sharpe_ratio", "tracking_error_vs_benchmark"):
        assert report.value(name).pre is None, name
        assert report.value(name).post is None, name
    # Volatility and tracking error carry the same condition, so one line.
    assert [code.code for code in report.diagnostics] == [
        ErrorCode.MISSING_VOLATILITY
    ]
    # Return and beta do not need the matrix and stay available.
    assert report.value("expected_return").pre == pytest.approx(0.092)
    assert report.value("beta").pre == pytest.approx(1.04)


def test_a_missing_benchmark_leaves_only_tracking_error_null() -> None:
    report = compare(
        _book((0.6, 0.4)),
        _book((0.6, 0.4)),
        _inputs(benchmark=None),
    )

    assert report.value("tracking_error_vs_benchmark").pre is None
    assert report.value("volatility").pre == pytest.approx(0.0208**0.5)
    assert [code.code for code in report.diagnostics] == [ErrorCode.MISSING_BENCHMARK]


def test_zero_volatility_makes_sharpe_undefined_rather_than_infinite() -> None:
    zero = np.zeros((2, 2), dtype=np.float64)

    report = compare(
        _book((0.0, 0.0), cash=1.0),
        _book((0.0, 0.0), cash=1.0),
        _inputs(expected_returns=(0.0, 0.0), covariance=zero),
    )

    assert report.value("volatility").pre == 0.0
    sharpe = report.value("sharpe_ratio")
    assert sharpe.pre is None
    assert sharpe.method.endswith("has no denominator.")
    assert [code.code for code in report.diagnostics] == [ErrorCode.ZERO_DENOMINATOR]


def test_metric_units_are_fixed_per_metric() -> None:
    report = compare(_book((0.6, 0.4)), _book((0.6, 0.4)), _inputs())

    assert {name: block.unit for name, block in report.values.items()} == {
        "expected_return": "DECIMAL",
        "volatility": "DECIMAL",
        "sharpe_ratio": "RATIO",
        "beta": "RATIO",
        "tracking_error_vs_benchmark": "DECIMAL",
    }


def test_the_two_books_must_share_the_universe_order() -> None:
    inputs = _inputs()
    other = Book(tickers=("BBB", "AAA"), asset_weights=(0.6, 0.4), cash_weight=0.0)

    with pytest.raises(ValueError):
        compare(_book((0.6, 0.4)), other, inputs)
