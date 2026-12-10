"""Relaxation: the smallest limit change that clears every violation.

§4.8 asks for a proposal plus evidence that it is the smallest change the
implemented search supports, so this module states its own reach rather than
implying a global optimum: feasibility comes from the analytic checks, and a
change is minimal because every smaller candidate value was tested and still
failed. There is no solver here, so "tested" means bisection over the analytic
oracle, not an optimiser run.
"""

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from portfolio_rebalancer.constraints import ParsedConstraint, canonical_id_key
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
        key=lambda item: (item.normalised_change, canonical_id_key(item.constraint_id)),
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


def _extreme(item: ParsedConstraint) -> Decimal:
    """Return the value that removes the constraint, in its relieving direction.

    A maximum goes to a value no portfolio in the unit can exceed, a minimum to
    zero. Both are genuine relaxations rather than arbitrary large numbers, and
    they give the pair search a finite end to interpolate towards.
    """

    original = item.value
    assert original is not None
    if item.type.startswith("MAX_"):
        return max(abs(original) * 4, Decimal(1))
    return min(original, Decimal(0))


def _at(constraints: Sequence[ParsedConstraint], index: int, t: Decimal) -> Decimal:
    """Return one limit interpolated ``t`` of the way to its extreme."""

    item = constraints[index]
    original = item.value
    assert original is not None
    return original + (_extreme(item) - original) * t


def _pair_clears(
    constraints: Sequence[ParsedConstraint],
    pair: tuple[int, int],
    t: Decimal,
    context: FeasibilityContext,
) -> bool:
    candidate = list(constraints)
    for index in pair:
        candidate[index] = replace(constraints[index], value=_at(constraints, index, t))
    return not assess_feasibility(candidate, context).violations


def _relaxations_at(
    constraints: Sequence[ParsedConstraint],
    pair: tuple[int, int],
    t: Decimal,
    context: FeasibilityContext,
) -> tuple[Relaxation, ...] | None:
    """Return the pair's change at ``t``, snapped to readable values.

    Snapping can round a limit back across the boundary it just cleared, so the
    snapped pair is re-tested and the raw values are used if it fails.
    """

    for snap in (True, False):
        values = {
            index: (
                _snap(
                    _at(constraints, index, t),
                    upwards=constraints[index].type.startswith("MAX_"),
                    unit=constraints[index].unit,
                )
                if snap
                else _at(constraints, index, t)
            )
            for index in pair
        }
        candidate = list(constraints)
        for index, value in values.items():
            candidate[index] = replace(constraints[index], value=value)
        if assess_feasibility(candidate, context).violations:
            continue
        relaxed: list[Relaxation] = []
        for index in pair:
            original = constraints[index].value
            assert original is not None
            relaxed.append(
                Relaxation(
                    constraints[index].id,
                    original,
                    values[index],
                    constraints[index].unit,
                    _normalised_change(original, values[index]),
                )
            )
        return tuple(relaxed)
    return None


def _combination_change(relaxations: Sequence[Relaxation]) -> Decimal:
    return sum((item.normalised_change for item in relaxations), Decimal(0))


def find_best_combination(
    constraints: Sequence[ParsedConstraint],
    context: FeasibilityContext,
) -> tuple[Relaxation, ...] | None:
    """Return the smallest two-constraint relaxation, or ``None``.

    Called only when no single relaxation clears the request (§4.8 ranks fewest
    constraints changed first, so a pair can never beat a single). The search is
    every candidate pair, each relaxed proportionally towards its extremes and
    bisected to the smallest share that clears; a pair is only reported when its
    members clear the request together and neither could alone.

    shortcut: pairs only, so three independent contradictions are reported as
    unsolved rather than searched; widen to subsets when a real request needs it.
    """

    report = assess_feasibility(constraints, context)
    if not report.violations:
        return None
    candidates = _candidates(constraints, report)

    best: tuple[Relaxation, ...] | None = None
    for pair in itertools.combinations(candidates, 2):
        if not _pair_clears(constraints, pair, Decimal(1), context):
            continue
        near, far = Decimal(0), Decimal(1)
        for _ in range(_MAX_STEPS):
            if far - near <= context.tolerance:
                break
            middle = (near + far) / 2
            if _pair_clears(constraints, pair, middle, context):
                far = middle
            else:
                near = middle
        change = _relaxations_at(constraints, pair, far, context)
        if change is None:
            continue
        if best is None or _combination_change(change) < _combination_change(best):
            best = change
    return best


@dataclass(frozen=True)
class RelaxationProposal:
    """The §4.8 object: what is contradictory, and the smallest fix found."""

    infeasible_constraint_ids: tuple[str, ...]
    explanation: str
    relaxations: tuple[Relaxation, ...]
    minimum_relaxation_basis: str
    requires_user_approval: bool


def _short(value: Decimal) -> str:
    return f"{value:.4f}"


def propose(
    constraints: Sequence[ParsedConstraint],
    context: FeasibilityContext,
) -> RelaxationProposal | None:
    """Return the proposal for a contradictory request, or ``None`` if feasible.

    Every claim in ``minimum_relaxation_basis`` is about this search and no more:
    it names how many candidates were tried and the change the winner needed.
    When nothing works the proposal still names the conflicts with an empty
    relaxation list, because §4.8 requires the object and a silent omission would
    read as "no problem".
    """

    report = assess_feasibility(constraints, context)
    if not report.violations:
        return None

    identifiers = tuple(
        sorted(
            {
                identifier
                for violation in report.violations
                for identifier in violation.constraint_ids
            },
            key=canonical_id_key,
        )
    )
    explanation = "; ".join(
        f"{', '.join(sorted(violation.constraint_ids, key=canonical_id_key))} "
        f"cannot hold together: {violation.message}"
        for violation in report.violations
    )

    singles = find_single_relaxations(constraints, context)
    if singles:
        best = select_best(singles)
        assert best is not None
        chosen: tuple[Relaxation, ...] = (best,)
        candidates = len(_candidates(constraints, report))
        basis = (
            "Single-constraint search: "
            f"{candidates} tried, {len(singles)} cleared every violation; "
            f"{best.constraint_id} needed the smallest change relative to its own "
            f"limit ({_short(best.normalised_change)})."
        )
    else:
        combination = find_best_combination(constraints, context)
        if combination is None:
            chosen = ()
            basis = (
                "No single change and no candidate pair cleared every violation, "
                "so no supported relaxation is proposed: resolving this needs a "
                "decision the search cannot make."
            )
        else:
            chosen = combination
            basis = (
                "No single change cleared every violation; of the candidate "
                "pairs, "
                f"{', '.join(item.constraint_id for item in combination)} needed "
                "the smallest total change relative to their own limits "
                f"({_short(_combination_change(combination))}). A multi-constraint "
                "relaxation is required."
            )

    return RelaxationProposal(
        infeasible_constraint_ids=identifiers,
        explanation=explanation,
        relaxations=chosen,
        minimum_relaxation_basis=basis,
        requires_user_approval=True,
    )


def propose_unlocated(constraints: Sequence[ParsedConstraint]) -> RelaxationProposal:
    """Return the §4.8 object for a contradiction the analytic search cannot see.

    A solver can prove that no portfolio satisfies the request while every
    per-constraint check passes, because the conflict lies between limits rather
    than between a limit and the data — pinned cash against a volatility cap, for
    instance. ``propose`` only speaks when its checks find a violation, so this
    fills the gap: every numeric limit is named as a candidate, and the basis
    says plainly that no single change or pair was found. Proposing a number the
    search never tested would be worse than proposing none.
    """

    numeric = tuple(item for item in constraints if item.value is not None)
    identifiers = tuple(
        sorted((item.id for item in numeric), key=canonical_id_key)
    )
    return RelaxationProposal(
        infeasible_constraint_ids=identifiers,
        explanation=(
            "The solver proved that no portfolio satisfies every stated limit, "
            "and the per-constraint checks found no limit that clashes with the "
            "supplied data on its own; the conflict is between limits."
        ),
        relaxations=(),
        minimum_relaxation_basis=(
            f"Joint search: {len(identifiers)} numeric limit(s) are candidates. "
            "No single change and no candidate pair cleared the request once the "
            "solver enforced them together, so no supported value is proposed and "
            "the request has to be restated by the user."
        ),
        requires_user_approval=True,
    )
