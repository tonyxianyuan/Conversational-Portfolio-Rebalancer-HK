"""Budget-identity feasibility: floors that overflow and caps that cannot fill."""

from decimal import Decimal

from portfolio_rebalancer.constraints import ParsedConstraint
from portfolio_rebalancer.feasibility import (
    FeasibilityContext,
    assess_feasibility,
    check_budget_identity,
)
from portfolio_rebalancer.models import ConstraintUnit

TOLERANCE = Decimal("0.00000001")
TICKERS = ("AAA", "BBB", "CCC")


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


def _context(cash_weight: str = "0.10") -> FeasibilityContext:
    return FeasibilityContext(
        tickers=TICKERS,
        weights={
            "AAA": Decimal("0.40"),
            "BBB": Decimal("0.30"),
            "CCC": Decimal("0.20"),
        },
        cash_weight=Decimal(cash_weight),
        tolerance=TOLERANCE,
    )


def test_floors_summing_above_one_are_infeasible() -> None:
    constraints = [
        _constraint("C1", "MIN_POSITION_WEIGHT", "0.50", "AAA"),
        _constraint("C2", "MIN_POSITION_WEIGHT", "0.40", "BBB"),
        _constraint("C3", "MIN_CASH_WEIGHT", "0.20"),
    ]

    violations = check_budget_identity(
        constraints,
        tickers=TICKERS,
        tolerance=TOLERANCE,
    )

    assert [violation.constraint_ids for violation in violations] == [
        ("C1", "C2", "C3")
    ]
    assert "1.10" in violations[0].message


def test_caps_that_cannot_fill_the_budget_are_infeasible() -> None:
    constraints = [
        _constraint("C1", "MAX_POSITION_WEIGHT", "0.20", "AAA"),
        _constraint("C2", "MAX_POSITION_WEIGHT", "0.20", "BBB"),
        _constraint("C3", "MAX_POSITION_WEIGHT", "0.20", "CCC"),
        _constraint("C4", "MAX_CASH_WEIGHT", "0.20"),
    ]

    violations = check_budget_identity(
        constraints,
        tickers=TICKERS,
        tolerance=TOLERANCE,
    )

    assert [violation.constraint_ids for violation in violations] == [
        ("C1", "C2", "C3", "C4")
    ]
    assert "0.80" in violations[0].message


def test_one_uncapped_ticker_makes_the_cap_test_inapplicable() -> None:
    constraints = [
        _constraint("C1", "MAX_POSITION_WEIGHT", "0.20", "AAA"),
        _constraint("C2", "MAX_POSITION_WEIGHT", "0.20", "BBB"),
        _constraint("C3", "MAX_CASH_WEIGHT", "0.20"),
    ]

    assert (
        check_budget_identity(constraints, tickers=TICKERS, tolerance=TOLERANCE)
        == ()
    )


def test_minimum_cash_alone_can_exhaust_the_budget() -> None:
    constraints = [_constraint("C1", "MIN_CASH_WEIGHT", "1.2")]

    violations = check_budget_identity(
        constraints,
        tickers=TICKERS,
        tolerance=TOLERANCE,
    )

    assert [violation.constraint_ids for violation in violations] == [("C1",)]
    assert "1.2" in violations[0].message


def test_the_tighter_of_two_duplicate_limits_is_the_one_cited() -> None:
    constraints = [
        _constraint("C1", "MIN_POSITION_WEIGHT", "0.30", "AAA"),
        _constraint("C2", "MIN_POSITION_WEIGHT", "0.60", "AAA"),
        _constraint("C3", "MIN_CASH_WEIGHT", "0.50"),
    ]

    violations = check_budget_identity(
        constraints,
        tickers=TICKERS,
        tolerance=TOLERANCE,
    )

    assert violations[0].constraint_ids == ("C2", "C3")


def test_tolerance_decides_the_boundary() -> None:
    inside = [
        _constraint("C1", "MIN_POSITION_WEIGHT", "1.000000001", "AAA"),
    ]
    outside = [
        _constraint("C1", "MIN_POSITION_WEIGHT", "1.000001", "AAA"),
    ]

    assert check_budget_identity(inside, tickers=TICKERS, tolerance=TOLERANCE) == ()
    assert check_budget_identity(outside, tickers=TICKERS, tolerance=TOLERANCE)


def test_a_generous_set_is_feasible() -> None:
    constraints = [
        _constraint("C1", "MIN_POSITION_WEIGHT", "0.05", "AAA"),
        _constraint("C2", "MAX_POSITION_WEIGHT", "0.60", "AAA"),
        _constraint("C3", "MIN_CASH_WEIGHT", "0.05"),
        _constraint("C4", "MAX_CASH_WEIGHT", "0.30"),
    ]

    report = assess_feasibility(constraints, _context())

    assert report.feasible
    assert report.violations == ()
