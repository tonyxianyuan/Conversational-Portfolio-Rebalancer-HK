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
from dataclasses import dataclass
from decimal import Decimal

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

    def weight(self, ticker: str) -> Decimal:
        return self.weights.get(ticker, Decimal(0))


def build_context(
    portfolio: NormalizedPortfolio,
    validated: ValidatedInputs,
) -> FeasibilityContext:
    """Project the normalized portfolio onto the universe for the checks."""

    held = {position.ticker: position.weight for position in portfolio.positions}
    tickers = portfolio.universe.tickers
    return FeasibilityContext(
        tickers=tickers,
        weights={ticker: held.get(ticker, Decimal(0)) for ticker in tickers},
        cash_weight=portfolio.cash_weight,
        tolerance=to_decimal(
            validated.calculation_config.numerical_tolerances.constraint
        ),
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

    return FeasibilityReport(
        violations=check_budget_identity(
            constraints,
            tickers=context.tickers,
            tolerance=context.tolerance,
        ),
    )
