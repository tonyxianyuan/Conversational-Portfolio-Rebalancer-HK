"""Single-constraint relaxation search: direction, minimality, and candidates."""

from decimal import Decimal

from portfolio_rebalancer.constraints import ParsedConstraint
from portfolio_rebalancer.feasibility import FeasibilityContext
from portfolio_rebalancer.models import ConstraintUnit
from portfolio_rebalancer.relaxation import find_single_relaxations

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


def test_a_floor_is_lowered_and_a_cap_is_raised() -> None:
    constraints = [
        _constraint("C1", "MIN_POSITION_WEIGHT", "0.20", "AAA"),
        _constraint("C2", "MAX_POSITION_WEIGHT", "0.10", "AAA"),
    ]

    relaxations = find_single_relaxations(constraints, _context())

    by_id = {item.constraint_id: item for item in relaxations}
    assert set(by_id) == {"C1", "C2"}
    # Both are restored to the other constraint's limit: the smallest move that
    # makes the pair consistent again.
    assert by_id["C1"].proposed_limit < by_id["C1"].original_limit
    assert by_id["C2"].proposed_limit > by_id["C2"].original_limit
    assert by_id["C1"].proposed_limit == Decimal("0.1")
    assert by_id["C2"].proposed_limit == Decimal("0.2")


def test_the_proposed_value_is_the_smallest_that_works() -> None:
    constraints = [
        _constraint("C1", "MIN_POSITION_WEIGHT", "0.20", "AAA"),
        _constraint("C2", "MAX_POSITION_WEIGHT", "0.10", "AAA"),
    ]

    proposal = next(
        item
        for item in find_single_relaxations(constraints, _context())
        if item.constraint_id == "C2"
    )

    # The proposal is snapped to the DECIMAL quantum, not left at the raw
    # bisection residue.
    assert proposal.proposed_limit == Decimal("0.2")

    # One quantum tighter is still contradictory, so 0.2 is the smallest
    # proposal this search can make.
    tighter = [
        _constraint("C1", "MIN_POSITION_WEIGHT", "0.20", "AAA"),
        _constraint("C2", "MAX_POSITION_WEIGHT", "0.199999", "AAA"),
    ]
    assert find_single_relaxations(tighter, _context())


def test_an_exclusion_is_never_a_candidate() -> None:
    constraints = [
        _constraint("C1", "EXCLUDE_TICKER", "0.00", "AAA"),
        _constraint("C2", "MIN_POSITION_WEIGHT", "0.20", "AAA"),
        _constraint("C3", "MAX_POSITION_WEIGHT", "0.10", "AAA"),
    ]

    relaxations = find_single_relaxations(constraints, _context())

    assert {item.constraint_id for item in relaxations} == {"C2", "C3"}


def test_a_constraint_that_does_not_block_the_request_is_not_proposed() -> None:
    # The sector cap is loose; the contradiction is entirely between C1 and C2,
    # and the cited set keeps the search away from everything else.
    constraints = [
        _constraint("C1", "MIN_POSITION_WEIGHT", "0.20", "AAA"),
        _constraint("C2", "MAX_POSITION_WEIGHT", "0.10", "AAA"),
        _constraint("C3", "MAX_SECTOR_WEIGHT", "0.95", "Technology"),
    ]

    relaxations = find_single_relaxations(constraints, _context())

    assert {item.constraint_id for item in relaxations} == {"C1", "C2"}


def test_a_feasible_request_proposes_nothing() -> None:
    constraints = [_constraint("C1", "MAX_POSITION_WEIGHT", "0.60", "AAA")]

    assert find_single_relaxations(constraints, _context()) == ()


def test_no_single_relaxation_is_found_when_two_conflicts_are_independent() -> None:
    # AAA's floor exceeds its cap, and BBB's floor exceeds its cap. Lowering one
    # floor leaves the other pair broken, so no single change clears the set.
    constraints = [
        _constraint("C1", "MIN_POSITION_WEIGHT", "0.55", "AAA"),
        _constraint("C2", "MAX_POSITION_WEIGHT", "0.50", "AAA"),
        _constraint("C3", "MIN_POSITION_WEIGHT", "0.50", "BBB"),
        _constraint("C4", "MAX_POSITION_WEIGHT", "0.45", "BBB"),
    ]

    assert find_single_relaxations(constraints, _context()) == ()
