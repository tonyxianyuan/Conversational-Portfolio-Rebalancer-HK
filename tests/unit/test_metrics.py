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
    analyse,
    compare,
    factor_exposures,
    sector_exposures,
)

# Two assets: annual volatilities 0.20 and 0.10, correlation 0.50.
# cov = [[0.20*0.20, 0.50*0.20*0.10], [0.50*0.20*0.10, 0.10*0.10]]
COVARIANCE = np.array([[0.04, 0.01], [0.01, 0.01]], dtype=np.float64)
ANNUALIZATION = 252
# Three aligned periods. The portfolio return of each is 0.014, -0.016, 0.003
# for a 60/40 book, which is the only arithmetic the series tests rely on.
SERIES = ((0.01, 0.02), (-0.02, -0.01), (0.005, 0.0))


def _inputs(
    *,
    expected_returns: tuple[float | None, ...] = (0.10, 0.08),
    covariance: np.ndarray | None = COVARIANCE,
    benchmark: tuple[float, ...] | None = (0.5, 0.5),
    series: tuple[tuple[float | None, ...], ...] | None = SERIES,
    sortino_mar_annual: float = 0.0,
) -> MetricInputs:
    return MetricInputs(
        tickers=("AAA", "BBB"),
        expected_returns=expected_returns,
        betas=(1.2, 0.8),
        covariance=covariance,
        benchmark=benchmark,
        risk_free_rate_annual=0.03,
        series=series,
        sortino_mar_annual=sortino_mar_annual,
        annualization_factor=ANNUALIZATION,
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
    # Sharpe and Sortino both lack a denominator, for two different reasons.
    assert {code.code for code in report.diagnostics} == {ErrorCode.ZERO_DENOMINATOR}
    assert len(report.diagnostics) == 2


def test_metric_units_are_fixed_per_metric() -> None:
    report = compare(_book((0.6, 0.4)), _book((0.6, 0.4)), _inputs())

    assert {name: block.unit for name, block in report.values.items()} == {
        "expected_return": "DECIMAL",
        "volatility": "DECIMAL",
        "sharpe_ratio": "RATIO",
        "beta": "RATIO",
        "tracking_error_vs_benchmark": "DECIMAL",
        "concentration_risk": "DECIMAL",
        "sortino_ratio": "RATIO",
        "max_drawdown_estimate": "DECIMAL",
    }


def test_the_two_books_must_share_the_universe_order() -> None:
    inputs = _inputs()
    other = Book(tickers=("BBB", "AAA"), asset_weights=(0.6, 0.4), cash_weight=0.0)

    with pytest.raises(ValueError):
        compare(_book((0.6, 0.4)), other, inputs)



# --- Sector, concentration and factor exposures (P4.1b) -------------------

SECTORS = ("Technology", "Technology", "Financials")
GROWTH = (0.8, 0.2, -0.4)


def _three_inputs(
    *,
    benchmark: tuple[float, ...] | None = (0.5, 0.25, 0.25),
    growth: tuple[float | None, ...] = GROWTH,
) -> MetricInputs:
    return MetricInputs(
        tickers=("AAA", "BBB", "CCC"),
        expected_returns=(0.10, 0.08, 0.05),
        betas=(1.2, 0.8, 1.0),
        covariance=np.eye(3, dtype=np.float64) * 0.04,
        benchmark=benchmark,
        risk_free_rate_annual=0.03,
        sectors=SECTORS,
        factor_scores={"growth": growth},
    )


def _three_book(asset_weights: tuple[float, float, float], cash: float = 0.0) -> Book:
    return Book(
        tickers=("AAA", "BBB", "CCC"),
        asset_weights=asset_weights,
        cash_weight=cash,
    )


def test_sector_weights_are_summed_per_sector_for_both_books() -> None:
    report = sector_exposures(
        _three_book((0.4, 0.3, 0.3)),
        _three_book((0.2, 0.3, 0.5)),
        _three_inputs(),
    )

    rows = {row.sector: row for row in report.rows}
    assert rows["Technology"].pre == pytest.approx(0.7)
    assert rows["Technology"].post == pytest.approx(0.5)
    assert rows["Technology"].delta == pytest.approx(-0.2)
    assert rows["Financials"].pre == pytest.approx(0.3)
    # Benchmark: Technology 0.5 + 0.25 = 0.75, Financials 0.25.
    assert rows["Technology"].benchmark == pytest.approx(0.75)
    assert rows["Technology"].pre_delta_vs_benchmark == pytest.approx(-0.05)
    assert rows["Technology"].post_delta_vs_benchmark == pytest.approx(-0.25)
    assert report.diagnostics == ()


def test_sector_rows_are_ordered_by_name() -> None:
    report = sector_exposures(
        _three_book((0.4, 0.3, 0.3)),
        _three_book((0.4, 0.3, 0.3)),
        _three_inputs(),
    )

    assert [row.sector for row in report.rows] == ["Financials", "Technology"]


def test_a_sector_nobody_holds_is_not_published() -> None:
    # CCC is the only Financials name and neither book holds it, so a row would
    # have to read 0, 0, 0 - three zeros that say nothing and invite the reader
    # to think a sector was considered and rejected.
    report = sector_exposures(
        _three_book((0.5, 0.5, 0.0)),
        _three_book((0.4, 0.6, 0.0)),
        _three_inputs(benchmark=None),
    )

    assert [row.sector for row in report.rows] == ["Technology"]


def test_a_sector_only_the_benchmark_holds_is_still_published() -> None:
    # The benchmark is a view that has to be shown, so a sector the book has
    # left entirely still appears, with its benchmark weight beside a zero.
    report = sector_exposures(
        _three_book((0.5, 0.5, 0.0)),
        _three_book((0.4, 0.6, 0.0)),
        _three_inputs(),
    )

    rows = {row.sector: row for row in report.rows}
    assert set(rows) == {"Financials", "Technology"}
    assert rows["Financials"].pre == 0.0
    assert rows["Financials"].post == 0.0
    assert rows["Financials"].benchmark == pytest.approx(0.25)


def test_without_a_benchmark_the_sector_comparison_is_null_not_zero() -> None:
    report = sector_exposures(
        _three_book((0.4, 0.3, 0.3)),
        _three_book((0.4, 0.3, 0.3)),
        _three_inputs(benchmark=None),
    )

    for row in report.rows:
        assert row.benchmark is None
        assert row.pre_delta_vs_benchmark is None
        assert row.post_delta_vs_benchmark is None
        assert row.pre == pytest.approx(0.7 if row.sector == "Technology" else 0.3)
    assert [item.code for item in report.diagnostics] == [ErrorCode.MISSING_BENCHMARK]


def test_concentration_sums_the_five_largest_holdings() -> None:
    weights = (0.10, 0.20, 0.30, 0.25, 0.05, 0.10)
    inputs = MetricInputs(
        tickers=("A", "B", "C", "D", "E", "F"),
        expected_returns=(0.1,) * 6,
        betas=(1.0,) * 6,
        covariance=np.eye(6, dtype=np.float64),
        benchmark=None,
        risk_free_rate_annual=0.0,
    )
    book = Book(tickers=inputs.tickers, asset_weights=weights, cash_weight=0.0)

    report = compare(book, book, inputs)

    # The five largest are 0.30 + 0.25 + 0.20 + 0.10 + 0.10, leaving 0.05 out.
    assert report.value("concentration_risk").pre == pytest.approx(0.95)
    assert report.value("concentration_risk").unit == "DECIMAL"


def test_concentration_covers_the_invested_weight_when_there_are_few_holdings() -> None:
    report = compare(
        _three_book((0.32, 0.24, 0.24), cash=0.2),
        _three_book((0.32, 0.24, 0.24), cash=0.2),
        _three_inputs(),
    )

    # Cash is not a holding: the three names sum to the whole invested weight.
    assert report.value("concentration_risk").pre == pytest.approx(0.8)


def test_concentration_counts_small_holdings_as_holdings() -> None:
    # Six names summing to the whole book. A materiality threshold of 0.1 would
    # keep three and report 0.90, while the MAX_TOP5_WEIGHT check - which
    # filters nothing - grades the same book at 0.98.
    weights = (0.40, 0.30, 0.20, 0.05, 0.03, 0.02)
    inputs = MetricInputs(
        tickers=("A", "B", "C", "D", "E", "F"),
        expected_returns=(0.1,) * 6,
        betas=(1.0,) * 6,
        covariance=np.eye(6, dtype=np.float64),
        benchmark=None,
        risk_free_rate_annual=0.0,
    )
    book = Book(tickers=inputs.tickers, asset_weights=weights, cash_weight=0.0)

    report = compare(book, book, inputs)

    # 0.40 + 0.30 + 0.20 + 0.05 + 0.03, leaving 0.02 out.
    assert report.value("concentration_risk").pre == pytest.approx(0.98)


def test_factor_exposure_is_the_weight_that_carries_the_factor() -> None:
    report = factor_exposures(
        _three_book((0.4, 0.3, 0.3)),
        _three_book((0.2, 0.3, 0.5)),
        _three_inputs(),
    )

    growth = report.row("growth")
    # 0.4*0.8 + 0.3*0.2 + 0.3*(-0.4) = 0.26 and 0.2*0.8 + 0.3*0.2 + 0.5*(-0.4) = 0.02.
    assert growth.pre == pytest.approx(0.26)
    assert growth.post == pytest.approx(0.02)
    assert growth.delta == pytest.approx(-0.24)
    assert growth.coverage_pre == pytest.approx(1.0)
    assert growth.coverage_post == pytest.approx(1.0)
    # The other five factors are supplied by nobody, so they are unavailable.
    assert {item.code for item in report.diagnostics} == {
        ErrorCode.MISSING_FACTOR_EXPOSURE
    }
    assert len(report.diagnostics) == 5


def test_a_factor_exposure_counts_cash_as_zero_and_is_not_rescaled() -> None:
    # The published figure is the weight of the book carrying the factor, which
    # is what a MIN/MAX_FACTOR_EXPOSURE constraint limits. Dividing by the
    # covered weight instead would report 0.26 for the same book while the
    # constraint checked 0.208, so one response would both pass and breach a
    # limit at 0.25 depending on which number a reader believed.
    report = factor_exposures(
        _three_book((0.32, 0.24, 0.24), cash=0.2),
        _three_book((0.32, 0.24, 0.24), cash=0.2),
        _three_inputs(),
    )

    growth = report.row("growth")
    assert growth.pre == pytest.approx(0.32 * 0.8 + 0.24 * 0.2 + 0.24 * -0.4)
    assert growth.pre == pytest.approx(0.208)
    # Coverage is still reported, so a reader can see that cash was included at
    # zero rather than silently dropped.
    assert growth.coverage_pre == pytest.approx(0.8)
    assert growth.coverage_pre + 0.2 == pytest.approx(1.0)


def test_a_tiny_holding_without_a_score_still_makes_the_factor_unavailable() -> None:
    # One share in a billion of NAV is a real holding. Any threshold that
    # dropped it would publish a figure that ignores part of the portfolio,
    # which is exactly the failure a missing-input warning exists to prevent.
    report = factor_exposures(
        _three_book((1.0 - 1e-9, 1e-9, 0.0)),
        _three_book((1.0 - 1e-9, 1e-9, 0.0)),
        _three_inputs(growth=(0.8, None, -0.4)),
    )

    growth = report.row("growth")
    assert growth.pre is None
    assert growth.post is None
    assert growth.coverage_pre == pytest.approx(1.0 - 1e-9)
    assert any("growth" in item.message for item in report.diagnostics)


def test_a_fully_cash_book_has_zero_exposure_not_a_missing_one() -> None:
    # Nothing is held, so the weight carrying the factor is exactly zero and
    # that is a true statement, not an absence. Coverage is zero for the same
    # reason: no held weight carries a score because no weight is held.
    cash = _three_book((0.0, 0.0, 0.0), cash=1.0)

    report = factor_exposures(cash, cash, _three_inputs())

    growth = report.row("growth")
    assert growth.pre == 0.0
    assert growth.post == 0.0
    assert growth.coverage_pre == 0.0
    assert not any("growth" in item.message for item in report.diagnostics)


def test_partial_factor_coverage_reports_the_coverage_but_no_value() -> None:
    report = factor_exposures(
        _three_book((0.4, 0.3, 0.3)),
        _three_book((0.2, 0.3, 0.5)),
        _three_inputs(growth=(0.8, 0.2, None)),
    )

    growth = report.row("growth")
    assert growth.pre is None
    assert growth.post is None
    assert growth.delta is None
    assert growth.coverage_pre == pytest.approx(0.7)
    assert growth.coverage_post == pytest.approx(0.5)
    assert "null" in growth.method
    codes = [item.code for item in report.diagnostics]
    assert set(codes) == {ErrorCode.MISSING_FACTOR_EXPOSURE}
    # growth is partial, the other five are absent altogether.
    assert len(codes) == 6
    assert any("growth" in item.message for item in report.diagnostics)


def test_every_factor_is_published_even_when_the_scores_are_absent() -> None:
    report = factor_exposures(
        _three_book((0.4, 0.3, 0.3)),
        _three_book((0.4, 0.3, 0.3)),
        _three_inputs(),
    )

    assert set(report.rows) == {
        "growth",
        "value",
        "momentum",
        "quality",
        "low_volatility",
        "size",
    }
    # Only growth is supplied; the other five are unavailable, each with its own
    # condition, and none of them is reported as zero.
    for name in ("value", "momentum", "quality", "low_volatility", "size"):
        assert report.row(name).pre is None, name
    assert len(report.diagnostics) == 5


def test_analyse_reports_each_absent_input_once() -> None:
    inputs = _three_inputs(benchmark=None)

    report = analyse(
        _three_book((0.4, 0.3, 0.3)),
        _three_book((0.4, 0.3, 0.3)),
        inputs,
    )

    codes = [item.code for item in report.diagnostics]
    # Tracking error and the sector comparisons share one benchmark absence.
    assert codes.count(ErrorCode.MISSING_BENCHMARK) == 1


# --- Sortino and maximum drawdown (P4.1c) ---------------------------------

# Book returns for the 60/40 book over SERIES, written out rather than derived.
P0, P1, P2 = 0.014, -0.016, 0.003


def test_sortino_divides_by_the_annualised_downside_deviation() -> None:
    report = compare(_book((0.6, 0.4)), _book((0.6, 0.4)), _inputs())

    downside = (P1**2 / 3) ** 0.5 * ANNUALIZATION**0.5
    assert report.value("sortino_ratio").pre == pytest.approx(0.092 / downside)
    assert report.value("sortino_ratio").unit == "RATIO"


def test_sortino_uses_a_period_mar_derived_from_the_annual_one() -> None:
    report = compare(
        _book((0.6, 0.4)),
        _book((0.6, 0.4)),
        _inputs(sortino_mar_annual=0.05),
    )

    # mar_period = 0.05/252, so only the middle period falls short.
    shortfall = P1 - 0.05 / ANNUALIZATION
    downside = (shortfall**2 / 3) ** 0.5 * ANNUALIZATION**0.5
    assert report.value("sortino_ratio").pre == pytest.approx((0.092 - 0.05) / downside)


def test_max_drawdown_is_the_worst_peak_to_trough_decline() -> None:
    report = compare(_book((0.6, 0.4)), _book((0.6, 0.4)), _inputs())

    # The curve peaks at 1.014 and the next period multiplies it by 0.984, so the
    # relative decline is exactly that period's loss; the third period recovers
    # part of it and is not the worst.
    assert report.value("max_drawdown_estimate").pre == pytest.approx(0.016)
    assert report.value("max_drawdown_estimate").unit == "DECIMAL"


def test_a_period_that_omits_a_held_asset_is_dropped_whole() -> None:
    broken = (
        (0.01, 0.02),
        (-0.02, None),
        (0.005, 0.0),
    )

    report = compare(
        _book((0.6, 0.4)),
        _book((0.6, 0.4)),
        _inputs(series=broken),
    )

    # Only the two aligned periods survive, and neither one loses money, so the
    # drawdown is zero and the Sortino denominator is zero.
    assert report.value("max_drawdown_estimate").pre == 0.0
    assert report.value("sortino_ratio").pre is None
    assert {code.code for code in report.diagnostics} == {ErrorCode.ZERO_DENOMINATOR}


def test_one_aligned_period_is_not_a_series() -> None:
    report = compare(
        _book((0.6, 0.4)),
        _book((0.6, 0.4)),
        _inputs(series=((0.01, 0.02), (-0.02, None))),
    )

    for name in ("sortino_ratio", "max_drawdown_estimate"):
        assert report.value(name).pre is None, name
    assert [code.code for code in report.diagnostics] == [
        ErrorCode.MISSING_RETURN_SERIES
    ]


def test_an_absent_series_leaves_both_series_metrics_null() -> None:
    report = compare(
        _book((0.6, 0.4)),
        _book((0.6, 0.4)),
        _inputs(series=None),
    )

    assert report.value("sortino_ratio").pre is None
    assert report.value("max_drawdown_estimate").pre is None
    assert "return_series" in report.value("sortino_ratio").method
    assert [code.code for code in report.diagnostics] == [
        ErrorCode.MISSING_RETURN_SERIES
    ]


# --- Inputs the arithmetic cannot describe (P4.1d) -------------------------


def test_a_matrix_that_gives_a_negative_variance_is_refused() -> None:
    # det = 0.04*0.01 - 0.04*0.04 < 0, so the supplied correlations contradict
    # the supplied volatilities. For a 60/40 book the quadratic form is
    # 0.0144 - 0.0192 + 0.0016 = -0.0032, and there is no real square root of it.
    # Publishing 0.0 would claim a riskless book.
    covariance = np.array([[0.04, -0.04], [-0.04, 0.01]], dtype=np.float64)

    report = compare(
        _book((0.6, 0.4)),
        _book((0.6, 0.4)),
        _inputs(covariance=covariance),
    )

    assert report.value("volatility").pre is None
    assert report.value("sharpe_ratio").pre is None
    codes = {item.code for item in report.diagnostics}
    assert ErrorCode.MATRIX_NOT_PSD in codes


def test_an_equity_curve_that_overflows_is_reported_rather_than_compared() -> None:
    # Two periods of a 6e307 simple return compound past the double range. An
    # infinite equity value has no peak-to-trough decline, so the figure is
    # withheld instead of being compared against infinity.
    series = ((1e308, 1e308), (1e308, 1e308))

    report = compare(_book((0.6, 0.4)), _book((0.6, 0.4)), _inputs(series=series))

    assert report.value("max_drawdown_estimate").pre is None
    codes = {item.code for item in report.diagnostics}
    assert ErrorCode.METRIC_NOT_FINITE in codes
