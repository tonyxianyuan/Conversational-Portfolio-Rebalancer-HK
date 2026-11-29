"""Bound-constraint feasibility: one feasible and one impossible case each."""

from decimal import Decimal

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraints import ParsedConstraint
from portfolio_rebalancer.feasibility import (
    FeasibilityContext,
    assess_feasibility,
    check_cash_bounds,
    check_position_bounds,
    check_sector_bounds,
    check_top5_bounds,
)
from portfolio_rebalancer.models import ConstraintUnit

TOLERANCE = Decimal("0.00000001")
SECTORS = {"AAA": "Technology", "BBB": "Technology", "CCC": "Financials"}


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


def _context(
    *,
    tickers: tuple[str, ...] = ("AAA", "BBB", "CCC"),
    benchmark: dict[str, Decimal] | None = None,
) -> FeasibilityContext:
    weights = {"AAA": Decimal("0.40"), "BBB": Decimal("0.30"), "CCC": Decimal("0.20")}
    sectors = dict(SECTORS)
    weights = {ticker: weights.get(ticker, Decimal("0.05")) for ticker in tickers}
    sectors = {ticker: sectors.get(ticker, "Other") for ticker in tickers}
    return FeasibilityContext(
        tickers=tickers,
        weights=weights,
        cash_weight=Decimal("0.10"),
        tolerance=TOLERANCE,
        sectors=sectors,
        benchmark_weights=benchmark,
    )


def test_position_floor_above_cap_is_infeasible() -> None:
    constraints = [
        _constraint("C1", "MIN_POSITION_WEIGHT", "0.50", "AAA"),
        _constraint("C2", "MAX_POSITION_WEIGHT", "0.30", "AAA"),
    ]

    violations = check_position_bounds(constraints, tolerance=TOLERANCE)

    assert [violation.constraint_ids for violation in violations] == [("C1", "C2")]


def test_position_floor_above_the_whole_portfolio_is_infeasible() -> None:
    constraints = [_constraint("C1", "MIN_POSITION_WEIGHT", "1.5", "AAA")]

    violations = check_position_bounds(constraints, tolerance=TOLERANCE)

    assert "whole portfolio" in violations[0].message


def test_negative_position_cap_is_infeasible() -> None:
    constraints = [_constraint("C1", "MAX_POSITION_WEIGHT", "-0.10", "AAA")]

    violations = check_position_bounds(constraints, tolerance=TOLERANCE)

    assert violations[0].constraint_ids == ("C1",)


def test_position_bounds_inside_their_room_are_feasible() -> None:
    constraints = [
        _constraint("C1", "MIN_POSITION_WEIGHT", "0.10", "AAA"),
        _constraint("C2", "MAX_POSITION_WEIGHT", "0.50", "AAA"),
    ]

    assert check_position_bounds(constraints, tolerance=TOLERANCE) == ()


def test_cash_floor_above_cap_is_infeasible() -> None:
    constraints = [
        _constraint("C1", "MIN_CASH_WEIGHT", "0.40"),
        _constraint("C2", "MAX_CASH_WEIGHT", "0.30"),
    ]

    violations = check_cash_bounds(constraints, tolerance=TOLERANCE)

    assert [violation.constraint_ids for violation in violations] == [("C1", "C2")]


def test_cash_bounds_within_range_are_feasible() -> None:
    constraints = [
        _constraint("C1", "MIN_CASH_WEIGHT", "0.05"),
        _constraint("C2", "MAX_CASH_WEIGHT", "0.30"),
    ]

    assert check_cash_bounds(constraints, tolerance=TOLERANCE) == ()


def test_sector_floor_above_cap_is_infeasible() -> None:
    constraints = [
        _constraint("C1", "MIN_SECTOR_WEIGHT", "0.50", "Technology"),
        _constraint("C2", "MAX_SECTOR_WEIGHT", "0.40", "Technology"),
    ]

    violations = check_sector_bounds(constraints, _context()).violations

    assert [violation.constraint_ids for violation in violations] == [("C1", "C2")]


def test_sector_floor_above_what_its_members_can_reach_is_infeasible() -> None:
    constraints = [
        _constraint("C1", "MIN_SECTOR_WEIGHT", "0.50", "Technology"),
        _constraint("C2", "MAX_POSITION_WEIGHT", "0.20", "AAA"),
        _constraint("C3", "MAX_POSITION_WEIGHT", "0.20", "BBB"),
    ]

    violations = check_sector_bounds(constraints, _context()).violations

    assert violations[0].constraint_ids == ("C1", "C2", "C3")
    assert "0.40" in violations[0].message


def test_sector_cap_below_its_members_floor_is_infeasible() -> None:
    constraints = [
        _constraint("C1", "MAX_SECTOR_WEIGHT", "0.50", "Technology"),
        _constraint("C2", "MIN_POSITION_WEIGHT", "0.30", "AAA"),
        _constraint("C3", "MIN_POSITION_WEIGHT", "0.30", "BBB"),
    ]

    violations = check_sector_bounds(constraints, _context()).violations

    assert violations[0].constraint_ids == ("C1", "C2", "C3")


def test_sector_floor_that_leaves_no_room_for_cash_is_infeasible() -> None:
    constraints = [
        _constraint("C1", "MIN_SECTOR_WEIGHT", "0.85", "Technology"),
        _constraint("C2", "MIN_CASH_WEIGHT", "0.20"),
    ]

    violations = check_sector_bounds(constraints, _context()).violations

    assert violations[0].constraint_ids == ("C1", "C2")


def test_sector_bounds_inside_their_room_are_feasible() -> None:
    constraints = [
        _constraint("C1", "MIN_SECTOR_WEIGHT", "0.30", "Technology"),
        _constraint("C2", "MAX_SECTOR_WEIGHT", "0.70", "Technology"),
    ]

    assert check_sector_bounds(constraints, _context()).violations == ()


def test_active_weight_without_a_benchmark_is_unknown_not_infeasible() -> None:
    constraints = [
        _constraint("C1", "MAX_SECTOR_ACTIVE_WEIGHT", "0.05", "Technology"),
    ]

    outcome = check_sector_bounds(constraints, _context())

    assert outcome.violations == ()
    assert [unknown.code for unknown in outcome.unknowns] == [
        ErrorCode.MISSING_BENCHMARK
    ]


def test_sector_floor_further_above_the_benchmark_than_allowed_is_infeasible() -> None:
    constraints = [
        _constraint("C1", "MAX_SECTOR_ACTIVE_WEIGHT", "0.05", "Technology"),
        _constraint("C2", "MIN_SECTOR_WEIGHT", "0.50", "Technology"),
    ]

    violations = check_sector_bounds(
        constraints,
        _context(benchmark={"AAA": Decimal("0.20"), "BBB": Decimal("0.10")}),
    ).violations

    assert violations[0].constraint_ids == ("C1", "C2")
    assert "0.30" in violations[0].message


def test_sector_cap_further_below_the_benchmark_than_allowed_is_infeasible() -> None:
    constraints = [
        _constraint("C1", "MAX_SECTOR_ACTIVE_WEIGHT", "0.05", "Technology"),
        _constraint("C2", "MAX_SECTOR_WEIGHT", "0.10", "Technology"),
    ]

    violations = check_sector_bounds(
        constraints,
        _context(benchmark={"AAA": Decimal("0.20"), "BBB": Decimal("0.10")}),
    ).violations

    assert violations[0].constraint_ids == ("C1", "C2")


def test_active_weight_within_reach_is_feasible() -> None:
    constraints = [
        _constraint("C1", "MAX_SECTOR_ACTIVE_WEIGHT", "0.10", "Technology"),
        _constraint("C2", "MIN_SECTOR_WEIGHT", "0.20", "Technology"),
        _constraint("C3", "MAX_SECTOR_WEIGHT", "0.40", "Technology"),
    ]

    outcome = check_sector_bounds(
        constraints,
        _context(benchmark={"AAA": Decimal("0.20"), "BBB": Decimal("0.10")}),
    )

    assert outcome.violations == ()
    assert outcome.unknowns == ()


def test_top5_cap_below_what_cash_leaves_is_infeasible() -> None:
    constraints = [
        _constraint("C1", "MAX_TOP5_WEIGHT", "0.80"),
        _constraint("C2", "MAX_CASH_WEIGHT", "0.10"),
    ]

    violations = check_top5_bounds(constraints, _context())

    assert violations[0].constraint_ids == ("C1", "C2")


def test_top5_cap_below_the_largest_floors_is_infeasible() -> None:
    tickers = ("AAA", "BBB", "CCC", "DDD", "EEE", "FFF")
    constraints = [
        _constraint("C1", "MAX_TOP5_WEIGHT", "0.40"),
        _constraint("C2", "MIN_POSITION_WEIGHT", "0.10", "AAA"),
        _constraint("C3", "MIN_POSITION_WEIGHT", "0.10", "BBB"),
        _constraint("C4", "MIN_POSITION_WEIGHT", "0.10", "CCC"),
        _constraint("C5", "MIN_POSITION_WEIGHT", "0.10", "DDD"),
        _constraint("C6", "MIN_POSITION_WEIGHT", "0.10", "EEE"),
    ]

    violations = check_top5_bounds(constraints, _context(tickers=tickers))

    assert "0.50" in violations[0].message


def test_top5_cap_with_enough_room_is_feasible() -> None:
    constraints = [
        _constraint("C1", "MAX_TOP5_WEIGHT", "0.95"),
        _constraint("C2", "MAX_CASH_WEIGHT", "0.10"),
    ]

    assert check_top5_bounds(constraints, _context()) == ()


def test_report_collects_violations_and_unknowns_together() -> None:
    constraints = [
        _constraint("C1", "MIN_POSITION_WEIGHT", "0.60", "AAA"),
        _constraint("C2", "MAX_POSITION_WEIGHT", "0.30", "AAA"),
        _constraint("C3", "MAX_SECTOR_ACTIVE_WEIGHT", "0.05", "Technology"),
    ]

    report = assess_feasibility(constraints, _context())

    assert not report.feasible
    assert [violation.constraint_ids for violation in report.violations] == [
        ("C1", "C2")
    ]
    assert report.unknowns[0].code is ErrorCode.MISSING_BENCHMARK
