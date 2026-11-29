"""Relaxation: the smallest limit change that clears every violation.

§4.8 asks for a proposal plus evidence that it is the smallest change the
implemented search supports, so this module states its own reach rather than
implying a global optimum: feasibility comes from the analytic checks, and a
change is minimal because every smaller candidate value was tested and still
failed. There is no solver here, so "tested" means bisection over the analytic
oracle, not an optimiser run.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from portfolio_rebalancer.constraints import ParsedConstraint
from portfolio_rebalancer.feasibility import (
    FeasibilityContext,
    FeasibilityReport,
    assess_feasibility,
)
from portfolio_rebalancer.models import ConstraintUnit

# Bisection ends once the bracket is within the constraint tolerance, and this
# caps the loop for values whose magnitude makes that take many halvings.
_MAX_STEPS = 200
# How many doublings are tried before a constraint is called innocent.
_MAX_DOUBLINGS = 64
# A bisected value is exact to the tolerance but unreadable, so the proposal is
# snapped to a quantum its unit can express, in the relieving direction.
_QUANTA = {ConstraintUnit.COUNT: Decimal(1), ConstraintUnit.HKD: Decimal("0.01")}
_DEFAULT_QUANTUM = Decimal("0.000001")


@dataclass(frozen=True)
class Relaxation:
    """One constraint's smallest restoring change."""

    constraint_id: str
    original_limit: Decimal
    proposed_limit: Decimal
    unit: ConstraintUnit | None
    normalised_change: Decimal


def _normalised_change(original: Decimal, proposed: Decimal) -> Decimal:
    """Return ``|change| / |original limit|``, the §4.8 ranking scale.

    Relative change makes a weight, an HKD amount and a trade count comparable
    without inventing a per-unit yardstick. A zero limit has no scale, so an
    absolute change is the only meaningful figure there.
    """

    change = abs(proposed - original)
    if original == 0:
        return change
    return change / abs(original)


def _id_key(identifier: str) -> tuple[int, int, str]:
    """Order C10 after C9, which a plain string comparison gets wrong."""

    suffix = identifier[1:]
    return (0, int(suffix), "") if suffix.isdigit() else (1, 0, identifier)


def select_best(
    relaxations: Sequence[Relaxation],
) -> Relaxation | None:
    """Return the top-ranked single relaxation: smallest change, then lowest ID.

    §4.8 orders by fewest constraints changed first; every entry here changes
    exactly one, so that key is constant and only the other two decide.
    """

    if not relaxations:
        return None
    return min(
        relaxations,
        key=lambda item: (item.normalised_change, _id_key(item.constraint_id)),
    )


def _clears(
    constraints: Sequence[ParsedConstraint],
    index: int,
    value: Decimal,
    context: FeasibilityContext,
) -> bool:
    """True when the set becomes feasible with one limit replaced."""

    candidate = list(constraints)
    candidate[index] = replace(constraints[index], value=value)
    return not assess_feasibility(candidate, context).violations


def _smallest_restoring(
    constraints: Sequence[ParsedConstraint],
    index: int,
    context: FeasibilityContext,
) -> Decimal | None:
    """Return the smallest enlarging value that clears every violation.

    ``None`` means this constraint is not what blocks the request: if moving it
    far enough in the enlarging direction never clears the set, relaxing it
    would not help and proposing it would mislead the caller.
    """

    item = constraints[index]
    original = item.value
    if original is None:
        return None

    # Every type is named for the side it bounds, so the prefix is the direction
    # that enlarges the feasible region: raise a maximum, lower a minimum.
    upwards = item.type.startswith("MAX_")
    span = abs(original) if original != 0 else Decimal(1)

    for _ in range(_MAX_DOUBLINGS):
        far = original + span if upwards else original - span
        if _clears(constraints, index, far, context):
            break
        span *= 2
    else:
        return None

    near = original
    for _ in range(_MAX_STEPS):
        if abs(far - near) <= context.tolerance:
            break
        middle = (near + far) / 2
        if _clears(constraints, index, middle, context):
            far = middle
        else:
            near = middle

    snapped = _snap(far, upwards=upwards, unit=item.unit)
    return snapped if _clears(constraints, index, snapped, context) else far


def _snap(value: Decimal, *, upwards: bool, unit: ConstraintUnit | None) -> Decimal:
    """Round a bisected limit to a quantum the unit can express.

    The direction matters: rounding the relieving way keeps the proposal
    feasible, while rounding back would reintroduce the contradiction by a
    fraction of a basis point.
    """

    quantum = _DEFAULT_QUANTUM if unit is None else _QUANTA.get(unit, _DEFAULT_QUANTUM)
    rounding = ROUND_CEILING if upwards else ROUND_FLOOR
    return value.quantize(quantum, rounding=rounding)


def _candidates(
    constraints: Sequence[ParsedConstraint],
    report: FeasibilityReport,
) -> tuple[int, ...]:
    """Return the constraints worth relaxing.

    The IDs a violation cites are the irreducible set when there is one; with no
    violation to cite, every numeric constraint is a candidate. An exclusion has
    no limit to move, and §4.8 forbids relaxing one automatically, so it is never
    a candidate in either case.
    """

    cited = {
        identifier
        for violation in report.violations
        for identifier in violation.constraint_ids
    }
    return tuple(
        index
        for index, item in enumerate(constraints)
        if item.value is not None
        and item.type != "EXCLUDE_TICKER"
        and (not cited or item.id in cited)
    )


def find_single_relaxations(
    constraints: Sequence[ParsedConstraint],
    context: FeasibilityContext,
) -> tuple[Relaxation, ...]:
    """Return every candidate's smallest restoring change, in source order."""

    report = assess_feasibility(constraints, context)
    if not report.violations:
        # Nothing is contradictory, so any "relaxation" would be invented.
        return ()

    found: list[Relaxation] = []
    for index in _candidates(constraints, report):
        item = constraints[index]
        value = _smallest_restoring(constraints, index, context)
        if value is None or item.value is None:
            continue
        found.append(
            Relaxation(
                item.id,
                item.value,
                value,
                item.unit,
                _normalised_change(item.value, value),
            )
        )
    return tuple(found)
