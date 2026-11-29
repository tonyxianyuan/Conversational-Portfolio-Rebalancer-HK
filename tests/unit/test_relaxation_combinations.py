"""Multi-constraint relaxation: the pair that actually clears the request."""

from decimal import Decimal

from portfolio_rebalancer.constraints import ParsedConstraint
from portfolio_rebalancer.feasibility import FeasibilityContext
from portfolio_rebalancer.models import ConstraintUnit
from portfolio_rebalancer.relaxation import (
    find_best_combination,
    find_single_relaxations,
)

TOLERANCE = Decimal("0.00000001")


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


def _context() -> FeasibilityContext:
    return FeasibilityContext(
        tickers=("AAA", "BBB", "CCC"),
        weights={
            "AAA": Decimal("0.40"),
            "BBB": Decimal("0.30"),
            "CCC": Decimal("0.20"),
        },
        cash_weight=Decimal("0.10"),
        tolerance=TOLERANCE,
        sectors={"AAA": "Technology", "BBB": "Technology", "CCC": "Financials"},
    )


def _two_independent_conflicts() -> list[ParsedConstraint]:
    return [
        _constraint("C1", "MIN_POSITION_WEIGHT", "0.55", "AAA"),
        _constraint("C2", "MAX_POSITION_WEIGHT", "0.50", "AAA"),
        _constraint("C3", "MIN_POSITION_WEIGHT", "0.50", "BBB"),
        _constraint("C4", "MAX_POSITION_WEIGHT", "0.45", "BBB"),
    ]


def test_no_single_relaxation_clears_two_independent_conflicts() -> None:
    assert find_single_relaxations(_two_independent_conflicts(), _context()) == ()


def test_the_chosen_pair_is_the_one_that_clears_the_request() -> None:
    # Raising either cap would leave the other conflict broken, so only the two
    # floors clear the request together.
    combination = find_best_combination(_two_independent_conflicts(), _context())

    assert combination is not None
    assert {item.constraint_id for item in combination} == {"C1", "C3"}
    by_id = {item.constraint_id: item for item in combination}
    assert by_id["C1"].proposed_limit == Decimal("0.495")
    assert by_id["C3"].proposed_limit == Decimal("0.45")


def test_the_smallest_clearing_pair_wins() -> None:
    # {C1, C3} needs a 10% move on both floors; every cap pair needs a larger
    # share because a cap has to travel further to clear the same conflict.
    combination = find_best_combination(_two_independent_conflicts(), _context())

    assert combination is not None
    total = sum((item.normalised_change for item in combination), Decimal(0))
    assert total == Decimal("0.2")


def test_three_independent_conflicts_have_no_pair_solution() -> None:
    constraints = [
        *[item for item in _two_independent_conflicts()],
        _constraint("C5", "MIN_POSITION_WEIGHT", "0.30", "CCC"),
        _constraint("C6", "MAX_POSITION_WEIGHT", "0.25", "CCC"),
    ]

    assert find_best_combination(constraints, _context()) is None


def test_a_feasible_request_has_no_combination() -> None:
    constraints = [_constraint("C1", "MAX_POSITION_WEIGHT", "0.60", "AAA")]

    assert find_best_combination(constraints, _context()) is None
