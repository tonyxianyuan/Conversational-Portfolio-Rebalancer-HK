"""Feasibility: reject a constraint set that no portfolio can satisfy.

The checks here are analytic, not a solver call. Each one proves a contradiction
from the numbers alone — floors that already exceed the budget, caps too tight to
reach it — so an impossible request is reported as ``INFEASIBLE`` with evidence
before any optimizer runs. That ordering matters: a solver handed an impossible
problem fails with a numerical message that tells the client nothing, and a
solver handed a nearly impossible one can return a point that violates a
constraint by more than the tolerance while looking successful.

A feasible verdict is therefore *not* a promise. It means no contradiction was
found analytically; the optimizer still has to find a point, and the post-trade
recheck still has to confirm it. Feasibility only removes the requests that can
be proved impossible.

Every check returns a :class:`Violation` naming the constraints responsible, and
unknowns are kept separate: a constraint that cannot be evaluated is missing
data (``DATA_INSUFFICIENT``), never a contradiction.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraints import ParsedConstraint, canonical_id_key
from portfolio_rebalancer.models import (
    ConstraintUnit,
    Diagnostic,
    NumericConstraint,
    UserObjective,
)
from portfolio_rebalancer.money import to_decimal
from portfolio_rebalancer.normalization import NormalizedPortfolio
from portfolio_rebalancer.numerical import CovarianceResult
from portfolio_rebalancer.validation import ValidatedInputs


def _cited(identifiers: Sequence[str]) -> str:
    """Render cited IDs in canonical order, so ``C1, C2`` never reads ``C2, C1``."""

    return ", ".join(sorted(identifiers, key=canonical_id_key))


@dataclass(frozen=True)
class Violation:
    """One proven contradiction, citing the constraints that cause it."""

    constraint_ids: tuple[str, ...]
    message: str


@dataclass(frozen=True)
class FeasibilityReport:
    """What the analytic checks found.

    ``violations`` prove ``INFEASIBLE``; ``unknowns`` are constraints whose data
    is absent, which the status mapping turns into ``DATA_INSUFFICIENT``. Both
    may be non-empty, and the contract's priority order decides which status wins.
    """

    violations: tuple[Violation, ...] = ()
    unknowns: tuple[Diagnostic, ...] = ()

    @property
    def feasible(self) -> bool:
        """True when nothing was proven impossible and nothing is unknown."""

        return not self.violations and not self.unknowns

    def diagnostics(self) -> tuple[Diagnostic, ...]:
        """Return the evidence as diagnostics, contradictions before unknowns.

        §4.0 ranks a proven contradiction above an unevaluable constraint, so a
        caller reading the first diagnostic sees the reason that decided the
        status even when both kinds are present.
        """

        return (
            *(
                Diagnostic(
                    code=ErrorCode.CONSTRAINTS_INFEASIBLE,
                    message=(
                        "user_objective: constraints "
                        f"{_cited(violation.constraint_ids)} cannot all hold: "
                        f"{violation.message}"
                    ),
                    field_path="structured_constraints",
                )
                for violation in self.violations
            ),
            *self.unknowns,
        )


@dataclass(frozen=True)
class FeasibilityContext:
    """The portfolio state every analytic check reads, aligned to the universe."""

    tickers: tuple[str, ...]
    weights: Mapping[str, Decimal]
    cash_weight: Decimal
    tolerance: Decimal
    sectors: Mapping[str, str] = field(default_factory=dict)
    benchmark_weights: Mapping[str, Decimal] | None = None
    covariance: CovarianceResult | None = None
    betas: Mapping[str, Decimal] = field(default_factory=dict)
    factor_scores: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    expected_returns: Mapping[str, float] = field(default_factory=dict)
    lots_by_ticker: Mapping[str, int] = field(default_factory=dict)

    def weight(self, ticker: str) -> Decimal:
        return self.weights.get(ticker, Decimal(0))

    def members(self, sector: str) -> tuple[str, ...]:
        return tuple(
            ticker for ticker in self.tickers if self.sectors.get(ticker) == sector
        )


def build_context(
    portfolio: NormalizedPortfolio,
    validated: ValidatedInputs,
    *,
    covariance: CovarianceResult | None = None,
) -> FeasibilityContext:
    """Project the normalized portfolio onto the universe for the checks."""

    held = {position.ticker: position.weight for position in portfolio.positions}
    universe = portfolio.universe
    return FeasibilityContext(
        tickers=universe.tickers,
        weights={ticker: held.get(ticker, Decimal(0)) for ticker in universe.tickers},
        cash_weight=portfolio.cash_weight,
        tolerance=to_decimal(
            validated.calculation_config.numerical_tolerances.constraint
        ),
        sectors=universe.sector_by_ticker,
        benchmark_weights=universe.benchmark_weights,
        covariance=covariance,
        betas={
            asset.ticker: to_decimal(asset.require_beta())
            for asset in validated.market_data.assets
        },
        factor_scores={
            asset.ticker: {
                name: value
                for name, value in asset.factor_exposures.model_dump().items()
                if value is not None
            }
            for asset in validated.market_data.assets
            if asset.factor_exposures is not None
        },
        expected_returns={
            asset.ticker: asset.expected_return_annual
            for asset in validated.market_data.assets
            if asset.expected_return_annual is not None
        },
        lots_by_ticker={
            position.ticker: len(position.cost_lots or ())
            for position in validated.portfolio_state.positions
        },
    )


def _is_tighter(value: Decimal, current: Decimal, direction: str) -> bool:
    """True when ``value`` binds harder than ``current`` in ``direction``."""

    return value > current if direction == "max" else value < current


def _values_by_target(
    constraints: Sequence[ParsedConstraint],
    constraint_type: str,
    *,
    tightest: str,
) -> dict[str, tuple[Decimal, str]]:
    """Return the binding value per target, with the ID that states it.

    ``tightest`` is ``"max"`` for a floor and ``"min"`` for a cap: when the same
    limit is stated twice, only the tighter one can bind, and citing the tighter
    one is what makes the diagnostic actionable.
    """

    binding: dict[str, tuple[Decimal, str]] = {}
    for item in constraints:
        if item.type != constraint_type or item.target is None:
            continue
        if item.value is None:
            continue
        current = binding.get(item.target)
        if current is None or _is_tighter(item.value, current[0], tightest):
            binding[item.target] = (item.value, item.id)
    return binding


def _scalar(
    constraints: Sequence[ParsedConstraint],
    constraint_type: str,
    *,
    tightest: str,
) -> tuple[Decimal, str] | None:
    """Return the binding value of a target-less constraint, with its ID."""

    values = [
        (item.value, item.id)
        for item in constraints
        if item.type == constraint_type and item.value is not None
    ]
    if not values:
        return None
    best = values[0]
    for candidate in values[1:]:
        if _is_tighter(candidate[0], best[0], tightest):
            best = candidate
    return best


def binding_values(
    constraints: Sequence[ParsedConstraint],
    constraint_type: str,
    *,
    tightest: str,
) -> dict[str, tuple[Decimal, str]]:
    """Return the binding limit per target, as a public view of the rule.

    The optimizer builds its constraint rows from the same binding rule the
    analytic checks use, because two readings of one constraint set is how a
    request is proven feasible by one stage and violated by the next.
    """

    return _values_by_target(constraints, constraint_type, tightest=tightest)


def binding_scalar(
    constraints: Sequence[ParsedConstraint],
    constraint_type: str,
    *,
    tightest: str,
) -> tuple[Decimal, str] | None:
    """Return the binding limit of a target-less constraint."""

    return _scalar(constraints, constraint_type, tightest=tightest)


def check_budget_identity(
    constraints: Sequence[ParsedConstraint],
    *,
    tickers: Sequence[str],
    tolerance: Decimal,
) -> tuple[Violation, ...]:
    """Prove incompatibility with ``sum(weights) + w_cash = 1``.

    Two contradictions are decidable without an optimizer: floors that already
    exceed one, and caps whose sum cannot reach one. The cap test only applies
    when every universe ticker and cash carry a cap, because one uncapped name
    makes the maximum attainable weight unbounded and therefore satisfiable.
    """

    floors = _values_by_target(constraints, "MIN_POSITION_WEIGHT", tightest="max")
    caps = _values_by_target(constraints, "MAX_POSITION_WEIGHT", tightest="min")
    cash_floor = _scalar(constraints, "MIN_CASH_WEIGHT", tightest="max")
    cash_cap = _scalar(constraints, "MAX_CASH_WEIGHT", tightest="min")

    violations: list[Violation] = []
    limit = Decimal(1)

    floor_total = sum((value for value, _ in floors.values()), Decimal(0))
    if cash_floor is not None:
        floor_total += cash_floor[0]
    if floor_total > limit + tolerance:
        cited = tuple(
            [identifier for _, identifier in floors.values()]
            + ([cash_floor[1]] if cash_floor is not None else [])
        )
        violations.append(
            Violation(
                constraint_ids=cited,
                message=(
                    f"minimum position and cash weights sum to {floor_total}, "
                    f"above the 1 + {format(tolerance, 'f')} budget"
                ),
            )
        )

    every_ticker_capped = all(ticker in caps for ticker in tickers)
    if every_ticker_capped and cash_cap is not None:
        cap_total = sum((value for value, _ in caps.values()), Decimal(0))
        cap_total += cash_cap[0]
        if cap_total < limit - tolerance:
            cited = tuple(
                [identifier for _, identifier in caps.values()] + [cash_cap[1]]
            )
            violations.append(
                Violation(
                    constraint_ids=cited,
                    message=(
                        f"maximum position and cash weights sum to {cap_total}, "
                        f"below the 1 - {tolerance} the portfolio identity requires"
                    ),
                )
            )

    return tuple(violations)


def assess_feasibility(
    constraints: Sequence[ParsedConstraint],
    context: FeasibilityContext,
) -> FeasibilityReport:
    """Run every analytic check and collect what was proven or is unknown."""

    sectors = check_sector_bounds(constraints, context)
    risk = check_risk_bounds(constraints, context)
    violations = [
        *check_budget_identity(
            constraints,
            tickers=context.tickers,
            tolerance=context.tolerance,
        ),
        *check_position_bounds(constraints, tolerance=context.tolerance),
        *sectors.violations,
        *check_cash_bounds(constraints, tolerance=context.tolerance),
        *check_top5_bounds(constraints, context),
        *risk.violations,
    ]
    return FeasibilityReport(
        violations=tuple(violations),
        unknowns=(*sectors.unknowns, *risk.unknowns),
    )


def constraints_from_objective(
    objective: UserObjective,
) -> tuple[ParsedConstraint, ...]:
    """Return the structured constraints in the shape the checks consume.

    Only the structured channel is read. The objective text is P2.1's concern,
    and §4.0 ranks a text-versus-structure conflict above feasibility, so
    re-parsing it here could only produce a second, competing reading.
    """

    parsed: list[ParsedConstraint] = []
    for entry in objective.structured_constraints or ():
        value: Decimal | None = None
        unit: ConstraintUnit | None = None
        if isinstance(entry, NumericConstraint):
            value = to_decimal(entry.value)
            unit = entry.unit
        parsed.append(
            ParsedConstraint(
                id=entry.id,
                type=entry.type,
                target=entry.target,
                value=value,
                unit=unit,
                source_text=entry.source_text or entry.id,
            )
        )
    return tuple(parsed)


@dataclass(frozen=True)
class _Outcome:
    """What one check family proved, plus what it could not evaluate."""

    violations: tuple[Violation, ...] = ()
    unknowns: tuple[Diagnostic, ...] = ()


def check_position_bounds(
    constraints: Sequence[ParsedConstraint],
    *,
    tolerance: Decimal,
) -> tuple[Violation, ...]:
    """Prove a single position impossible from its own limits.

    Three shapes are decidable: a floor above the cap for the same ticker, a
    floor above the whole portfolio, and a negative cap, which no weight can
    satisfy because weights are non-negative.

    Excluded tickers arrive pinned to ``[0, 0]``, so a floor stated on one cannot
    appear here as a violation: that conflict is `INPUT_ERROR` and
    :func:`exclusion_conflicts` decides it before the feasibility stage.
    """

    floors, caps = _position_bounds(constraints)
    violations: list[Violation] = []

    for ticker in sorted(set(floors) & set(caps)):
        floor, floor_id = floors[ticker]
        cap, cap_id = caps[ticker]
        if floor > cap + tolerance:
            violations.append(
                Violation(
                    constraint_ids=(floor_id, cap_id),
                    message=(
                        f"{ticker}: minimum weight {floor} exceeds the maximum "
                        f"weight {cap}"
                    ),
                )
            )

    for ticker, (floor, floor_id) in sorted(floors.items()):
        if floor > 1 + tolerance:
            violations.append(
                Violation(
                    constraint_ids=(floor_id,),
                    message=(
                        f"{ticker}: minimum weight {floor} exceeds the whole "
                        "portfolio"
                    ),
                )
            )

    for ticker, (cap, cap_id) in sorted(caps.items()):
        if cap < -tolerance:
            violations.append(
                Violation(
                    constraint_ids=(cap_id,),
                    message=f"{ticker}: maximum weight {cap} is negative",
                )
            )

    return tuple(violations)


def exclusion_conflicts(
    constraints: Sequence[ParsedConstraint],
    *,
    tolerance: Decimal,
    field_path: str = "structured_constraints",
) -> tuple[Diagnostic, ...]:
    """Return the limits that a stated exclusion has already made impossible.

    ``EXCLUDE_TICKER`` fixes that ticker's weight at zero, which turns the same
    inequality :func:`check_position_bounds` applies into a decidable conflict: a
    maximum on the ticker is satisfied by zero, and so is a floor of zero, but any
    floor above zero cannot hold in any portfolio.

    The verdict is ``INPUT_ERROR`` rather than ``INFEASIBLE`` because the two
    statements are the client's own and contradict each other before any market
    data is consulted (§4.0 rule 1, ahead of rule 2). Treating it as infeasibility
    would also hand §4.8 a candidate to relax, and relaxing either side is the
    wrong answer: an exclusion may only be changed by an explicit user decision,
    and the floor is not what needs restating — the request is.

    ``field_path`` names the document location the caller read these constraints
    from, since the same conflict arrives through either channel.
    """

    excluded: dict[str, str] = _exclusions(constraints)
    if not excluded:
        return ()

    floors = _values_by_target(constraints, "MIN_POSITION_WEIGHT", tightest="max")
    return tuple(
        Diagnostic(
            code=ErrorCode.CONSTRAINT_SELF_CONTRADICTION,
            message=(
                f"user_objective: {excluded[ticker]} excludes {ticker} but "
                f"{floor_id} requires a minimum weight of {floor} in it; an "
                "excluded position is held at weight 0, so the two cannot both "
                "hold"
            ),
            field_path=field_path,
        )
        for ticker, (floor, floor_id) in sorted(floors.items())
        if ticker in excluded and floor > tolerance
    )


def check_cash_bounds(
    constraints: Sequence[ParsedConstraint],
    *,
    tolerance: Decimal,
) -> tuple[Violation, ...]:
    """Prove a cash floor above its cap, or a negative cash cap."""

    floor = _scalar(constraints, "MIN_CASH_WEIGHT", tightest="max")
    cap = _scalar(constraints, "MAX_CASH_WEIGHT", tightest="min")
    violations: list[Violation] = []

    if floor is not None and cap is not None and floor[0] > cap[0] + tolerance:
        violations.append(
            Violation(
                constraint_ids=(floor[1], cap[1]),
                message=(
                    f"minimum cash weight {floor[0]} exceeds the maximum cash "
                    f"weight {cap[0]}"
                ),
            )
        )
    if cap is not None and cap[0] < -tolerance:
        violations.append(
            Violation(
                constraint_ids=(cap[1],),
                message=f"maximum cash weight {cap[0]} is negative",
            )
        )
    return tuple(violations)


def check_sector_bounds(
    constraints: Sequence[ParsedConstraint],
    context: FeasibilityContext,
) -> _Outcome:
    """Prove a sector limit impossible from the limits on its members.

    A sector's weight is the sum of its members' weights, so a sector floor above
    the total of its members' caps can never be met, and a sector cap below the
    total of their floors is already exceeded. Both are exact, not estimates.

    Exclusions reach these sums as pinned zero positions, so a sector whose
    members are mostly excluded has a correspondingly smaller reachable weight —
    which is how a floor that the exclusion has already made unreachable is
    proven, without inventing a second rule for sectors.
    """

    tolerance = context.tolerance
    floors = _values_by_target(constraints, "MIN_SECTOR_WEIGHT", tightest="max")
    caps = _values_by_target(constraints, "MAX_SECTOR_WEIGHT", tightest="min")
    position_floors, position_caps = _position_bounds(constraints)
    cash_floor = _scalar(constraints, "MIN_CASH_WEIGHT", tightest="max")

    violations: list[Violation] = []

    for sector in sorted(set(floors) & set(caps)):
        floor, floor_id = floors[sector]
        cap, cap_id = caps[sector]
        if floor > cap + tolerance:
            violations.append(
                Violation(
                    constraint_ids=(floor_id, cap_id),
                    message=(
                        f"sector {sector}: minimum weight {floor} exceeds the "
                        f"maximum weight {cap}"
                    ),
                )
            )

    for sector, (floor, floor_id) in sorted(floors.items()):
        members = context.members(sector)
        assert members, f"sector {sector!r} has no universe member"
        if all(ticker in position_caps for ticker in members):
            reachable = sum(
                (position_caps[ticker][0] for ticker in members), Decimal(0)
            )
            if reachable < floor - tolerance:
                cited = tuple(
                    [floor_id] + [position_caps[ticker][1] for ticker in members]
                )
                violations.append(
                    Violation(
                        constraint_ids=cited,
                        message=(
                            f"sector {sector}: minimum weight {floor} exceeds the "
                            f"{reachable} its members can reach together"
                        ),
                    )
                )
        reserved = cash_floor[0] if cash_floor is not None else Decimal(0)
        if floor > 1 - reserved + tolerance:
            cited = (floor_id,) if cash_floor is None else (floor_id, cash_floor[1])
            violations.append(
                Violation(
                    constraint_ids=cited,
                    message=(
                        f"sector {sector}: minimum weight {floor} does not fit "
                        f"beside the {reserved} reserved for cash"
                    ),
                )
            )

    for sector, (cap, cap_id) in sorted(caps.items()):
        members = context.members(sector)
        assert members, f"sector {sector!r} has no universe member"
        # A pinned zero (an excluded member) cannot be cited as a holding the
        # cap has to accommodate, so only positive floors contribute here.
        committed_floors = [
            position_floors[ticker]
            for ticker in members
            if ticker in position_floors and position_floors[ticker][0] > 0
        ]
        committed = sum((value for value, _ in committed_floors), Decimal(0))
        if committed > cap + tolerance:
            cited = tuple(
                [cap_id] + [identifier for _, identifier in committed_floors]
            )
            violations.append(
                Violation(
                    constraint_ids=cited,
                    message=(
                        f"sector {sector}: maximum weight {cap} is below the "
                        f"{committed} its members must hold"
                    ),
                )
            )
    active = _values_by_target(
        constraints, "MAX_SECTOR_ACTIVE_WEIGHT", tightest="min"
    )
    if not active:
        return _Outcome(violations=tuple(violations))

    if context.benchmark_weights is None:
        return _Outcome(
            violations=tuple(violations),
            unknowns=(
                Diagnostic(
                    code=ErrorCode.MISSING_BENCHMARK,
                    message=(
                        "user_objective: a sector active-weight limit cannot be "
                        "evaluated without portfolio_state.benchmark.weights"
                    ),
                    field_path="benchmark.weights",
                ),
            ),
        )

    for sector, (limit, limit_id) in sorted(active.items()):
        members = context.members(sector)
        assert members, f"sector {sector!r} has no universe member"
        benchmark = sum(
            (context.benchmark_weights.get(ticker, Decimal(0)) for ticker in members),
            Decimal(0),
        )
        lower = floors[sector][0] if sector in floors else Decimal(0)
        if sector in caps:
            upper = caps[sector][0]
        else:
            upper = 1 - (cash_floor[0] if cash_floor is not None else Decimal(0))
        if upper < lower:
            continue  # already reported as a floor above its cap
        if lower > benchmark + limit + tolerance:
            violations.append(
                Violation(
                    constraint_ids=tuple(
                        [limit_id] + ([floors[sector][1]] if sector in floors else [])
                    ),
                    message=(
                        f"sector {sector}: minimum weight {lower} is further above "
                        f"the benchmark {benchmark} than the active limit {limit}"
                    ),
                )
            )
        elif upper < benchmark - limit - tolerance:
            violations.append(
                Violation(
                    constraint_ids=tuple(
                        [limit_id] + ([caps[sector][1]] if sector in caps else [])
                    ),
                    message=(
                        f"sector {sector}: the highest reachable weight {upper} is "
                        f"further below the benchmark {benchmark} than the active "
                        f"limit {limit} allows"
                    ),
                )
            )

    return _Outcome(violations=tuple(violations))


def check_top5_bounds(
    constraints: Sequence[ParsedConstraint],
    context: FeasibilityContext,
) -> tuple[Violation, ...]:
    """Prove a top-5 cap below what the five largest weights must already hold.

    With five or fewer names the top five *are* the portfolio, so the floor is
    what cash cannot hold; with more names, the five largest position floors are
    a lower bound on the five largest weights.
    """

    top5 = _scalar(constraints, "MAX_TOP5_WEIGHT", tightest="min")
    if top5 is None:
        return ()

    floors = _values_by_target(constraints, "MIN_POSITION_WEIGHT", tightest="max")
    cash_cap = _scalar(constraints, "MAX_CASH_WEIGHT", tightest="min")
    cited = [top5[1]]
    reachable = Decimal(0)

    if len(context.tickers) <= 5:
        if cash_cap is not None:
            reachable = max(reachable, 1 - cash_cap[0])
            cited.append(cash_cap[1])
        floor_total = sum((value for value, _ in floors.values()), Decimal(0))
        if floor_total > reachable:
            reachable = floor_total
            cited.extend(identifier for _, identifier in floors.values())
    else:
        largest = sorted(
            (value for value, _ in floors.values()),
            reverse=True,
        )[:5]
        reachable = sum(largest, Decimal(0))
        cited.extend(identifier for _, identifier in floors.values())

    if top5[0] < reachable - context.tolerance:
        return (
            Violation(
                constraint_ids=tuple(cited),
                message=(
                    f"top-5 maximum weight {top5[0]} is below the {reachable} the "
                    "largest positions must already hold"
                ),
            ),
        )
    return ()

# ---------------------------------------------------------------------------
# Risk and exposure constraints, which need the covariance and the asset data
# ---------------------------------------------------------------------------


def _exclusions(constraints: Sequence[ParsedConstraint]) -> dict[str, str]:
    """Return each excluded ticker and the ID of the constraint excluding it."""

    excluded: dict[str, str] = {}
    for item in constraints:
        if item.type == "EXCLUDE_TICKER" and item.target is not None:
            excluded.setdefault(item.target, item.id)
    return excluded


def _position_bounds(
    constraints: Sequence[ParsedConstraint],
) -> tuple[dict[str, tuple[Decimal, str]], dict[str, tuple[Decimal, str]]]:
    """Return the binding position floor and cap per ticker, exclusions included.

    An excluded ticker's only admissible weight is zero, so it enters the box as
    the degenerate ``[0, 0]`` rather than as a name with no bounds at all. Every
    data-dependent check then treats it like any other pinned position: a sector
    cannot reach a floor through a name it may not hold, a beta or factor extreme
    cannot borrow exposure from one, tracking distance counts the benchmark leg it
    cannot match, and a held exclusion becomes a forced sale.

    The contradiction between an exclusion and a floor on the same ticker is
    deliberately *not* reported here. It follows from the constraint set alone,
    before any market data is consulted, so it is `INPUT_ERROR` (§4.0 rule 1) and
    belongs to :func:`exclusion_conflicts`, which the pipeline runs first.
    Projecting the box instead of raising there keeps the checks that need data
    free of a degenerate box.
    """

    floors = _values_by_target(constraints, "MIN_POSITION_WEIGHT", tightest="max")
    caps = _values_by_target(constraints, "MAX_POSITION_WEIGHT", tightest="min")
    zero = Decimal(0)
    for ticker, exclusion_id in _exclusions(constraints).items():
        floors[ticker] = (zero, exclusion_id)
        caps[ticker] = (zero, exclusion_id)
    return floors, caps


def position_box(
    constraints: Sequence[ParsedConstraint],
) -> tuple[dict[str, Decimal], dict[str, Decimal]]:
    """Return the binding position floor and cap per ticker.

    ``position_box`` and :func:`cash_box` are the two halves of one projection,
    and the optimizer builds its bounds from them rather than re-deriving them:
    a second reading of the same constraints is how an exclusion would become
    ``[0, 0]`` in one stage and an unbounded name in the next.
    """

    floors, caps = _position_bounds(constraints)
    return (
        {ticker: value for ticker, (value, _) in floors.items()},
        {ticker: value for ticker, (value, _) in caps.items()},
    )


def _extreme_exposure(
    *,
    scores: Mapping[str, Decimal],
    floors: Mapping[str, Decimal],
    caps: Mapping[str, Decimal],
    cash_floor: Decimal,
    cash_cap: Decimal,
    maximise: bool,
) -> Decimal:
    """Return the extreme achievable ``sum(weight * score)`` over the whole budget.

    Cash is modelled as an item with score zero rather than as "whatever is
    left": for a minimum it competes with every positive score, and for a maximum
    it beats every negative one. Leaving it out would let the function claim a
    minimum obtainable exposure that is not obtainable. A linear objective over
    box constraints with one total is solved exactly by filling the best items
    first, so the result is attainable and no portfolio beats it.
    """

    items: list[tuple[str | None, Decimal]] = [
        (ticker, score) for ticker, score in scores.items()
    ]
    items.append((None, Decimal(0)))
    items.sort(key=lambda item: item[1], reverse=maximise)

    total = Decimal(0)
    remaining = Decimal(1)
    for name, score in items:
        floor = cash_floor if name is None else floors.get(name, Decimal(0))
        total += floor * score
        remaining -= floor
    if remaining <= 0:
        return total

    for name, score in items:
        if remaining <= 0:
            break
        floor = cash_floor if name is None else floors.get(name, Decimal(0))
        cap = cash_cap if name is None else caps.get(name, Decimal(1))
        room = cap - floor
        if room <= 0:
            continue
        take = min(room, remaining)
        total += take * score
        remaining -= take
    return total


def cash_box(constraints: Sequence[ParsedConstraint]) -> tuple[Decimal, Decimal]:
    """Return the cash floor and cap, defaulting to the unit interval."""

    floor = _scalar(constraints, "MIN_CASH_WEIGHT", tightest="max")
    cap = _scalar(constraints, "MAX_CASH_WEIGHT", tightest="min")
    return (
        floor[0] if floor is not None else Decimal(0),
        cap[0] if cap is not None else Decimal(1),
    )


def _missing_covariance() -> Diagnostic:
    return Diagnostic(
        code=ErrorCode.MISSING_VOLATILITY,
        message=(
            "user_objective: a risk limit cannot be evaluated because no "
            "covariance matrix was built; annual volatility is missing for at "
            "least one asset"
        ),
        field_path="assets",
    )


def _risk_floor(
    minimum_eigenvalue: float,
    distance: Decimal,
    size: int,
) -> Decimal:
    """Return ``sqrt(lambda_min) * distance / sqrt(n)`` as a proven sigma floor.

    For any weight vector ``d`` with ``w'Σw >= lambda_min * |d|^2`` and
    ``|d| >= distance / sqrt(n)``, the standard deviation is at least this value.
    """

    scale = (minimum_eigenvalue**0.5) if minimum_eigenvalue > 0 else 0.0
    return Decimal(str(scale * float(distance) / (size**0.5)))


def _tracking_distance(
    covariance: CovarianceResult,
    context: FeasibilityContext,
    floors: Mapping[str, Decimal],
    caps: Mapping[str, Decimal],
    cash_floor: Decimal,
    cash_cap: Decimal,
) -> Decimal:
    """Return the L1 distance from the box to the benchmark weights.

    The benchmark carries an implicit cash leg of ``1 - sum(weights)``: the
    universe reconciles benchmark weights against a ceiling of 1, so a benchmark
    that invests 95% holds 5% cash by construction. The portfolio's own cash
    floor and cap bound that leg, because holding cash is its choice. Leaving
    the leg out would understate how far the constraints already force the
    portfolio away from the benchmark, and a floor that is too low is a missed
    contradiction rather than a false one.
    """

    assert context.benchmark_weights is not None
    distance = Decimal(0)
    for ticker in covariance.tickers:
        benchmark = context.benchmark_weights.get(ticker, Decimal(0))
        floor = floors.get(ticker, Decimal(0))
        cap = caps.get(ticker, Decimal(1))
        distance += max(Decimal(0), floor - benchmark, benchmark - cap)
    invested = sum(context.benchmark_weights.values(), Decimal(0))
    benchmark_cash = max(Decimal(0), Decimal(1) - invested)
    return distance + max(
        Decimal(0),
        cash_floor - benchmark_cash,
        benchmark_cash - cash_cap,
    )


def _factor_vector(
    context: FeasibilityContext,
    factor: str,
) -> dict[str, Decimal] | None:
    """Return the factor score per universe ticker, or ``None`` if any is absent."""

    scores: dict[str, Decimal] = {}
    for ticker in context.tickers:
        values = context.factor_scores.get(ticker)
        if values is None or factor not in values:
            return None
        scores[ticker] = to_decimal(values[factor])
    return scores


def check_risk_bounds(
    constraints: Sequence[ParsedConstraint],
    context: FeasibilityContext,
) -> _Outcome:
    """Prove a volatility, tracking-error, beta, or turnover limit impossible.

    Every bound here is a proven floor or ceiling on what the box permits, so a
    failure is decidable without an optimizer. Risk limits without a covariance
    matrix are unknown rather than infeasible: the data is absent, not
    contradictory, and the contract maps those two cases to different statuses.
    """

    tolerance = context.tolerance
    cash_floor, cash_cap = cash_box(constraints)
    floors, caps = position_box(constraints)
    violations: list[Violation] = []
    unknowns: list[Diagnostic] = []

    volatility = _scalar(constraints, "MAX_VOLATILITY", tightest="min")
    tracking = _scalar(constraints, "MAX_TRACKING_ERROR", tightest="min")

    if volatility is not None or tracking is not None:
        if context.covariance is None:
            unknowns.append(_missing_covariance())
        else:
            covariance = context.covariance
            eigenvalue = covariance.report.min_eigenvalue
            size = len(covariance.tickers)

            if volatility is not None:
                invested = max(Decimal(0), 1 - cash_floor)
                floor_sigma = _risk_floor(eigenvalue, invested, size)
                if volatility[0] < floor_sigma - tolerance:
                    violations.append(
                        Violation(
                            constraint_ids=(volatility[1],),
                            message=(
                                f"maximum volatility {volatility[0]} is below the "
                                f"{floor_sigma} any portfolio over these assets "
                                "must carry"
                            ),
                        )
                    )

            if tracking is not None:
                if context.benchmark_weights is None:
                    unknowns.append(
                        Diagnostic(
                            code=ErrorCode.MISSING_BENCHMARK,
                            message=(
                                "user_objective: a tracking-error limit cannot be "
                                "evaluated without "
                                "portfolio_state.benchmark.weights"
                            ),
                            field_path="benchmark.weights",
                        )
                    )
                else:
                    distance = _tracking_distance(
                        covariance,
                        context,
                        floors,
                        caps,
                        cash_floor,
                        cash_cap,
                    )
                    floor_sigma = _risk_floor(eigenvalue, distance, size)
                    if tracking[0] < floor_sigma - tolerance:
                        violations.append(
                            Violation(
                                constraint_ids=(tracking[1],),
                                message=(
                                    f"maximum tracking error {tracking[0]} is "
                                    f"below the {floor_sigma} the constraints "
                                    "already force away from the benchmark"
                                ),
                            )
                        )

    min_beta = _scalar(constraints, "MIN_BETA", tightest="max")
    if min_beta is not None:
        highest = _extreme_exposure(
            scores=context.betas,
            floors=floors,
            caps=caps,
            cash_floor=cash_floor,
            cash_cap=cash_cap,
            maximise=True,
        )
        if highest < min_beta[0] - tolerance:
            violations.append(
                Violation(
                    constraint_ids=(min_beta[1],),
                    message=(
                        f"minimum beta {min_beta[0]} is above the highest beta "
                        f"{highest} the bounds allow"
                    ),
                )
            )

    max_beta = _scalar(constraints, "MAX_BETA", tightest="min")
    if max_beta is not None:
        lowest = _extreme_exposure(
            scores=context.betas,
            floors=floors,
            caps=caps,
            cash_floor=cash_floor,
            cash_cap=cash_cap,
            maximise=False,
        )
        if lowest > max_beta[0] + tolerance:
            violations.append(
                Violation(
                    constraint_ids=(max_beta[1],),
                    message=(
                        f"maximum beta {max_beta[0]} is below the lowest beta "
                        f"{lowest} the bounds allow"
                    ),
                )
            )

    for constraint_type, direction in (
        ("MIN_FACTOR_EXPOSURE", "min"),
        ("MAX_FACTOR_EXPOSURE", "max"),
    ):
        tightest = "max" if direction == "min" else "min"
        stated = _values_by_target(constraints, constraint_type, tightest=tightest)
        for factor, (limit, limit_id) in sorted(stated.items()):
            scores = _factor_vector(context, factor)
            if scores is None:
                unknowns.append(
                    Diagnostic(
                        code=ErrorCode.MISSING_FACTOR_EXPOSURE,
                        message=(
                            "user_objective: the "
                            f"{factor} factor exposure cannot be evaluated "
                            "because at least one universe asset has no score "
                            "for it"
                        ),
                        field_path="assets.factor_exposures",
                    )
                )
                continue
            if direction == "min":
                highest = _extreme_exposure(
                    scores=scores,
                    floors=floors,
                    caps=caps,
                    cash_floor=cash_floor,
                    cash_cap=cash_cap,
                    maximise=True,
                )
                if highest < limit - tolerance:
                    violations.append(
                        Violation(
                            constraint_ids=(limit_id,),
                            message=(
                                f"minimum {factor} exposure {limit} is above the "
                                f"highest {highest} the bounds allow"
                            ),
                        )
                    )
            else:
                lowest = _extreme_exposure(
                    scores=scores,
                    floors=floors,
                    caps=caps,
                    cash_floor=cash_floor,
                    cash_cap=cash_cap,
                    maximise=False,
                )
                if lowest > limit + tolerance:
                    violations.append(
                        Violation(
                            constraint_ids=(limit_id,),
                            message=(
                                f"maximum {factor} exposure {limit} is below the "
                                f"lowest {lowest} the bounds allow"
                            ),
                        )
                    )

    # A stated return floor is a linear function of the weights, so the highest
    # return the box can reach settles it without a solver. Without this check a
    # target above every attainable return would reach the optimizer, fail there,
    # and be reported as rule 5 (solver failure) instead of rule 2 (contradiction).
    minimum_return = _scalar(constraints, "MIN_EXPECTED_RETURN", tightest="max")
    if minimum_return is not None:
        missing = [
            ticker for ticker in context.tickers
            if ticker not in context.expected_returns
        ]
        if missing:
            unknowns.append(
                Diagnostic(
                    code=ErrorCode.MISSING_EXPECTED_RETURN,
                    message=(
                        "user_objective: an expected-return limit cannot be "
                        "evaluated because expected_return_annual is missing for "
                        + ", ".join(missing)
                    ),
                    field_path="assets",
                )
            )
        else:
            highest = _extreme_exposure(
                scores={
                    ticker: to_decimal(context.expected_returns[ticker])
                    for ticker in context.tickers
                },
                floors=floors,
                caps=caps,
                cash_floor=cash_floor,
                cash_cap=cash_cap,
                maximise=True,
            )
            if highest < minimum_return[0] - tolerance:
                violations.append(
                    Violation(
                        constraint_ids=(minimum_return[1],),
                        message=(
                            f"minimum expected return {minimum_return[0]} is "
                            f"above the highest return {highest} the bounds allow"
                        ),
                    )
                )

    # A realized-gain cap is decided by the sells the proposal actually makes, so
    # it belongs to post-trade verification. What is decidable here is whether the
    # cost basis needed to compute it exists at all: a held position without lots
    # would make the cap unevaluable, and returning OK with an unevaluated hard
    # constraint is the one outcome §4.0 rule 3 forbids.
    gain_cap = _scalar(constraints, "MAX_REALIZED_GAIN_HKD", tightest="min")
    if gain_cap is not None:
        missing_lots = [
            ticker
            for ticker in context.tickers
            if context.weight(ticker) > 0 and not context.lots_by_ticker.get(ticker)
        ]
        if missing_lots:
            unknowns.append(
                Diagnostic(
                    code=ErrorCode.MISSING_COST_LOT,
                    message=(
                        "portfolio_state.positions: cost_lots are missing for "
                        + ", ".join(missing_lots)
                        + ", so a realized-gain limit cannot be evaluated"
                    ),
                    field_path="positions",
                )
            )

    turnover = _scalar(constraints, "MAX_TURNOVER", tightest="min")
    if turnover is not None:
        required = _required_turnover(context, floors, caps) / 2
        if required > turnover[0] + tolerance:
            violations.append(
                Violation(
                    constraint_ids=(turnover[1],),
                    message=(
                        f"maximum turnover {turnover[0]} is below the {required} "
                        "one-way turnover the moved holdings already require"
                    ),
                )
            )

    max_trades = _scalar(constraints, "MAX_TRADES", tightest="min")
    if max_trades is not None:
        forced = _forced_trades(context, floors, caps, tolerance)
        if forced > int(max_trades[0]):
            violations.append(
                Violation(
                    constraint_ids=(max_trades[1],),
                    message=(
                        f"maximum trade count {max_trades[0]} is below the "
                        f"{forced} holdings that already sit outside their bounds"
                    ),
                )
            )

    return _Outcome(violations=tuple(violations), unknowns=tuple(unknowns))


def _required_turnover(
    context: FeasibilityContext,
    floors: Mapping[str, Decimal],
    caps: Mapping[str, Decimal],
) -> Decimal:
    """Return the total weight distance from today's weights to the box."""

    distance = Decimal(0)
    for ticker in context.tickers:
        current = context.weight(ticker)
        floor = floors.get(ticker, Decimal(0))
        cap = caps.get(ticker, Decimal(1))
        if current < floor:
            distance += floor - current
        elif current > cap:
            distance += current - cap
    return distance


def _forced_trades(
    context: FeasibilityContext,
    floors: Mapping[str, Decimal],
    caps: Mapping[str, Decimal],
    tolerance: Decimal,
) -> int:
    """Count the holdings whose current weight already violates their bounds."""

    forced = 0
    for ticker in context.tickers:
        current = context.weight(ticker)
        floor = floors.get(ticker, Decimal(0))
        cap = caps.get(ticker, Decimal(1))
        if current < floor - tolerance or current > cap + tolerance:
            forced += 1
    return forced
