"""Risk and exposure feasibility: one feasible and one impossible case each.

Every check here proves a bound from the box constraints alone, so the
"feasible" case is not "a solver found a portfolio" but "nothing was proven
impossible". The tests therefore assert the absence of a violation rather than
the existence of a solution, and each impossible case pins the constraint ID the
diagnostic must cite.
"""

from decimal import Decimal

import numpy as np

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraints import ParsedConstraint
from portfolio_rebalancer.feasibility import (
    FeasibilityContext,
    assess_feasibility,
    check_risk_bounds,
)
from portfolio_rebalancer.models import ConstraintUnit
from portfolio_rebalancer.numerical import CovarianceResult, NumericalQualityReport

TOLERANCE = Decimal("0.00000001")
TICKERS = ("AAA", "BBB", "CCC")
WEIGHTS = {"AAA": "0.40", "BBB": "0.30", "CCC": "0.20"}
# A diagonal covariance with variance 0.04 gives every asset a 20% volatility,
# so the proven floor for a fully invested three-asset portfolio is
# 0.2 / sqrt(3) = 0.11547.
VARIANCE = 0.04


def _constraint(
    identifier: str,
    constraint_type: str,
    value: str,
    target: str | None = None,
) -> ParsedConstraint:
    return ParsedConstraint(
        id=identifier,
        type=constraint_type,  # type: ignore[arg-type]
        target=target,
        value=Decimal(value),
        unit=ConstraintUnit.DECIMAL,
        source_text="test clause",
    )


def _covariance(size: int = 3, variance: float = VARIANCE) -> CovarianceResult:
    return CovarianceResult(
        tickers=TICKERS[:size],
        values=np.eye(size) * variance,
        report=NumericalQualityReport(
            n_assets=size,
            min_eigenvalue=variance,
            max_eigenvalue=variance,
            condition_number=1.0,
            max_off_diagonal_correlation=0.0,
        ),
    )


def _context(
    *,
    benchmark: dict[str, Decimal] | None = None,
    covariance: CovarianceResult | None = None,
    betas: dict[str, str] | None = None,
    factors: dict[str, dict[str, float]] | None = None,
) -> FeasibilityContext:
    beta_scores = {"AAA": "1.0", "BBB": "1.2", "CCC": "0.8"}
    factor_scores = {
        "AAA": {"value": 0.9},
        "BBB": {"value": 0.2},
        "CCC": {"value": 0.5},
    }
    return FeasibilityContext(
        tickers=TICKERS,
        weights={ticker: Decimal(WEIGHTS[ticker]) for ticker in TICKERS},
        cash_weight=Decimal("0.10"),
        tolerance=TOLERANCE,
        covariance=covariance,
        benchmark_weights=benchmark,
        betas={
            ticker: Decimal(value)
            for ticker, value in (betas or beta_scores).items()
        },
        factor_scores={
            ticker: {name: score for name, score in values.items()}
            for ticker, values in (factors or factor_scores).items()
        },
    )


# ---------------------------------------------------------------------------
# Volatility
# ---------------------------------------------------------------------------


def test_volatility_limit_above_the_proven_floor_is_feasible() -> None:
    constraints = [_constraint("C1", "MAX_VOLATILITY", "0.20")]
    context = _context(covariance=_covariance())

    outcome = check_risk_bounds(constraints, context)

    assert outcome.violations == ()
    assert outcome.unknowns == ()


def test_volatility_limit_below_the_proven_floor_is_infeasible() -> None:
    constraints = [_constraint("C1", "MAX_VOLATILITY", "0.05")]

    outcome = check_risk_bounds(constraints, _context(covariance=_covariance()))

    assert [violation.constraint_ids for violation in outcome.violations] == [("C1",)]
    assert "must carry" in outcome.violations[0].message


def test_volatility_limit_without_covariance_is_unknown_not_infeasible() -> None:
    constraints = [_constraint("C1", "MAX_VOLATILITY", "0.05")]

    outcome = check_risk_bounds(constraints, _context())

    assert outcome.violations == ()
    assert [diagnostic.code for diagnostic in outcome.unknowns] == [
        ErrorCode.MISSING_VOLATILITY
    ]


def test_volatility_limit_equal_to_the_floor_is_feasible_within_tolerance() -> None:
    constraints = [_constraint("C1", "MAX_VOLATILITY", "0.11547005")]

    outcome = check_risk_bounds(constraints, _context(covariance=_covariance()))

    assert outcome.violations == ()


# ---------------------------------------------------------------------------
# Tracking error
# ---------------------------------------------------------------------------


def test_tracking_error_at_the_benchmark_is_feasible() -> None:
    benchmark = {"AAA": Decimal("0.40"), "BBB": Decimal("0.30"), "CCC": Decimal("0.30")}
    constraints = [_constraint("C1", "MAX_TRACKING_ERROR", "0.05")]

    outcome = check_risk_bounds(
        constraints,
        _context(covariance=_covariance(), benchmark=benchmark),
    )

    assert outcome.violations == ()
    assert outcome.unknowns == ()


def test_tracking_error_below_the_forced_distance_is_infeasible() -> None:
    # The benchmark holds 5% of AAA but the objective demands at least 50%, so
    # every admissible portfolio is already 0.45 away from it.
    benchmark = {"AAA": Decimal("0.05"), "BBB": Decimal("0.50"), "CCC": Decimal("0.45")}
    constraints = [
        _constraint("C1", "MIN_POSITION_WEIGHT", "0.50", "AAA"),
        _constraint("C2", "MAX_TRACKING_ERROR", "0.01"),
    ]

    outcome = check_risk_bounds(
        constraints,
        _context(covariance=_covariance(), benchmark=benchmark),
    )

    assert [violation.constraint_ids for violation in outcome.violations] == [("C2",)]
    assert "force away from the benchmark" in outcome.violations[0].message


def test_tracking_error_counts_the_benchmark_cash_leg() -> None:
    # The benchmark invests 95%, so it holds 5% cash. A 50% cash floor already
    # puts the portfolio 0.45 away from it, and ignoring that leg would report
    # no contradiction.
    benchmark = {"AAA": Decimal("0.60"), "BBB": Decimal("0.30"), "CCC": Decimal("0.05")}
    constraints = [
        _constraint("C1", "MIN_CASH_WEIGHT", "0.50"),
        _constraint("C2", "MAX_TRACKING_ERROR", "0.01"),
    ]

    outcome = check_risk_bounds(
        constraints,
        _context(covariance=_covariance(), benchmark=benchmark),
    )

    assert [violation.constraint_ids for violation in outcome.violations] == [("C2",)]


def test_tracking_error_without_a_benchmark_is_unknown_not_infeasible() -> None:
    constraints = [_constraint("C1", "MAX_TRACKING_ERROR", "0.01")]

    outcome = check_risk_bounds(constraints, _context(covariance=_covariance()))

    assert outcome.violations == ()
    assert [diagnostic.code for diagnostic in outcome.unknowns] == [
        ErrorCode.MISSING_BENCHMARK
    ]
    assert outcome.unknowns[0].field_path == "benchmark.weights"


# ---------------------------------------------------------------------------
# Beta
# ---------------------------------------------------------------------------


def test_beta_floor_reachable_by_the_bounds_is_feasible() -> None:
    constraints = [_constraint("C1", "MIN_BETA", "0.50")]

    outcome = check_risk_bounds(constraints, _context())

    assert outcome.violations == ()


def test_beta_floor_above_the_highest_reachable_beta_is_infeasible() -> None:
    # The highest beta on offer is 1.2, and cash only drags the maximum down.
    constraints = [_constraint("C1", "MIN_BETA", "1.50")]

    outcome = check_risk_bounds(constraints, _context())

    assert [violation.constraint_ids for violation in outcome.violations] == [("C1",)]
    assert "highest beta" in outcome.violations[0].message


def test_beta_cap_reachable_by_cash_is_feasible() -> None:
    # Cash scores zero, so a 50% cash cap lets the portfolio reach beta 0.4:
    # half at zero plus half in the lowest-beta asset.
    constraints = [
        _constraint("C1", "MAX_CASH_WEIGHT", "0.50"),
        _constraint("C2", "MAX_BETA", "0.40"),
    ]

    outcome = check_risk_bounds(constraints, _context())

    assert outcome.violations == ()


def test_beta_cap_below_the_lowest_reachable_beta_is_infeasible() -> None:
    # Capping cash at 20% leaves 80% invested, and the lowest beta on offer is
    # 0.8, so the portfolio cannot go below 0.8 * 0.8 = 0.64.
    constraints = [
        _constraint("C1", "MAX_CASH_WEIGHT", "0.20"),
        _constraint("C2", "MAX_BETA", "0.50"),
    ]

    outcome = check_risk_bounds(constraints, _context())

    assert [violation.constraint_ids for violation in outcome.violations] == [("C2",)]
    assert "lowest beta 0.64" in outcome.violations[0].message


def test_beta_cap_is_satisfiable_by_cash_alone_without_a_cash_limit() -> None:
    # Without a cash cap the portfolio can hold cash only, so no positive beta
    # cap is impossible and reporting one would be a false negative.
    constraints = [_constraint("C1", "MAX_BETA", "0.01")]

    outcome = check_risk_bounds(constraints, _context())

    assert outcome.violations == ()


# ---------------------------------------------------------------------------
# Factor exposure
# ---------------------------------------------------------------------------


def test_factor_floor_reachable_by_the_bounds_is_feasible() -> None:
    constraints = [
        _constraint("C1", "MIN_FACTOR_EXPOSURE", "0.30", "value"),
    ]

    outcome = check_risk_bounds(constraints, _context())

    assert outcome.violations == ()
    assert outcome.unknowns == ()


def test_factor_floor_above_the_highest_score_is_infeasible() -> None:
    constraints = [
        _constraint("C1", "MIN_FACTOR_EXPOSURE", "2.00", "value"),
    ]

    outcome = check_risk_bounds(constraints, _context())

    assert [violation.constraint_ids for violation in outcome.violations] == [("C1",)]
    assert "minimum value exposure" in outcome.violations[0].message


def test_factor_cap_below_the_lowest_score_is_infeasible() -> None:
    # Forbidding cash removes the zero-score escape, so the lowest attainable
    # exposure is the smallest asset score, 0.2.
    constraints = [
        _constraint("C1", "MAX_CASH_WEIGHT", "0.00"),
        _constraint("C2", "MAX_FACTOR_EXPOSURE", "-1.00", "value"),
    ]

    outcome = check_risk_bounds(constraints, _context())

    assert [violation.constraint_ids for violation in outcome.violations] == [("C2",)]
    assert "maximum value exposure" in outcome.violations[0].message


def test_factor_exposure_with_a_missing_score_is_unknown_not_infeasible() -> None:
    constraints = [
        _constraint("C1", "MIN_FACTOR_EXPOSURE", "5.00", "value"),
    ]
    factors = {"AAA": {"value": 0.9}, "BBB": {"value": 0.2}}

    outcome = check_risk_bounds(constraints, _context(factors=factors))

    assert outcome.violations == ()
    assert [diagnostic.code for diagnostic in outcome.unknowns] == [
        ErrorCode.MISSING_FACTOR_EXPOSURE
    ]
    assert outcome.unknowns[0].field_path == "assets.factor_exposures"


# ---------------------------------------------------------------------------
# Turnover and trade count
# ---------------------------------------------------------------------------


def test_turnover_limit_above_what_the_box_requires_is_feasible() -> None:
    constraints = [_constraint("C1", "MAX_TURNOVER", "0.50")]

    outcome = check_risk_bounds(constraints, _context())

    assert outcome.violations == ()


def test_turnover_limit_below_the_forced_one_way_turnover_is_infeasible() -> None:
    # AAA sits at 40% and must reach 60%: a 0.20 weight move, i.e. 0.10 each way.
    constraints = [
        _constraint("C1", "MIN_POSITION_WEIGHT", "0.60", "AAA"),
        _constraint("C2", "MAX_TURNOVER", "0.05"),
    ]

    outcome = check_risk_bounds(constraints, _context())

    assert [violation.constraint_ids for violation in outcome.violations] == [("C2",)]
    assert "one-way turnover" in outcome.violations[0].message


def test_trade_limit_above_the_forced_trades_is_feasible() -> None:
    constraints = [_constraint("C1", "MAX_TRADES", "5")]

    outcome = check_risk_bounds(constraints, _context())

    assert outcome.violations == ()


def test_trade_limit_below_the_forced_trades_is_infeasible() -> None:
    # AAA at 40% against a 30% cap and BBB at 30% against a 20% cap must both
    # be reduced, so one trade cannot satisfy the box.
    constraints = [
        _constraint("C1", "MAX_POSITION_WEIGHT", "0.30", "AAA"),
        _constraint("C2", "MAX_POSITION_WEIGHT", "0.20", "BBB"),
        _constraint("C3", "MAX_TRADES", "1"),
    ]

    outcome = check_risk_bounds(constraints, _context())

    assert [violation.constraint_ids for violation in outcome.violations] == [("C3",)]
    assert "outside their bounds" in outcome.violations[0].message


def test_trade_limit_ignores_a_holdings_within_tolerance() -> None:
    # A cap of 40% + tolerance is satisfied by the current 40%.
    constraints = [
        _constraint("C1", "MAX_POSITION_WEIGHT", "0.400000001", "AAA"),
        _constraint("C2", "MAX_TRADES", "0"),
    ]

    outcome = check_risk_bounds(constraints, _context())

    assert outcome.violations == ()


# ---------------------------------------------------------------------------
# Composition
# ---------------------------------------------------------------------------


def test_assess_feasibility_reports_risk_violations_and_unknowns_together() -> None:
    constraints = [
        _constraint("C1", "MAX_CASH_WEIGHT", "0.20"),
        _constraint("C2", "MAX_BETA", "0.50"),
        _constraint("C3", "MAX_TRACKING_ERROR", "0.01"),
    ]

    report = assess_feasibility(constraints, _context(covariance=_covariance()))

    assert [violation.constraint_ids for violation in report.violations] == [("C2",)]
    assert [diagnostic.code for diagnostic in report.unknowns] == [
        ErrorCode.MISSING_BENCHMARK
    ]
    assert report.feasible is False
