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
from portfolio_rebalancer.constraints import ParsedConstraint
from portfolio_rebalancer.models import Diagnostic
from portfolio_rebalancer.money import to_decimal
from portfolio_rebalancer.normalization import NormalizedPortfolio
from portfolio_rebalancer.validation import ValidatedInputs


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


@dataclass(frozen=True)
class FeasibilityContext:
    """The portfolio state every analytic check reads, aligned to the universe."""

    tickers: tuple[str, ...]
    weights: Mapping[str, Decimal]
    cash_weight: Decimal
    tolerance: Decimal
    sectors: Mapping[str, str] = field(default_factory=dict)
    benchmark_weights: Mapping[str, Decimal] | None = None

    def weight(self, ticker: str) -> Decimal:
        return self.weights.get(ticker, Decimal(0))

    def members(self, sector: str) -> tuple[str, ...]:
        return tuple(
            ticker for ticker in self.tickers if self.sectors.get(ticker) == sector
        )


def build_context(
    portfolio: NormalizedPortfolio,
    validated: ValidatedInputs,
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
                    f"above the 1 + {tolerance} budget"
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
    ]
    return FeasibilityReport(
        violations=tuple(violations),
        unknowns=sectors.unknowns,
    )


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
    """

    floors = _values_by_target(constraints, "MIN_POSITION_WEIGHT", tightest="max")
    caps = _values_by_target(constraints, "MAX_POSITION_WEIGHT", tightest="min")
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
    """

    tolerance = context.tolerance
    floors = _values_by_target(constraints, "MIN_SECTOR_WEIGHT", tightest="max")
    caps = _values_by_target(constraints, "MAX_SECTOR_WEIGHT", tightest="min")
    position_floors = _values_by_target(
        constraints, "MIN_POSITION_WEIGHT", tightest="max"
    )
    position_caps = _values_by_target(
        constraints, "MAX_POSITION_WEIGHT", tightest="min"
    )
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
        committed = sum(
            (
                position_floors[ticker][0]
                for ticker in members
                if ticker in position_floors
            ),
            Decimal(0),
        )
        if committed > cap + tolerance:
            cited = tuple(
                [cap_id]
                + [
                    position_floors[ticker][1]
                    for ticker in members
                    if ticker in position_floors
                ]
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
