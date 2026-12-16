"""Post-trade verification: the rounded book, rechecked constraint by constraint.

Nothing here trusts the optimizer or the allocator. The post-trade state is
rebuilt from the rounded share counts and the final cash balance, and every
stated constraint is evaluated against that state from scratch — never against
the continuous target, and never by asking the solver whether it was satisfied.
That independence is the whole point: a stage that reuses its own working number
cannot detect its own mistake.

A failing check is not immediately a verdict. :func:`tightest` returns the limit
set a second attempt would need, so a rounded portfolio that overshoots by one
board lot can be re-solved rather than reported as impossible; the caller bounds
how many attempts that may take, and after the last one the response is
``INFEASIBLE`` with a proposal naming the rounded value.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

import numpy as np

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraints import ParsedConstraint, canonical_id_key
from portfolio_rebalancer.discrete import RoundedPortfolio, Trade, trade_fee
from portfolio_rebalancer.gains import fifo_relief
from portfolio_rebalancer.models import (
    ConstraintUnit,
    CostLot,
    Diagnostic,
    PipelineFailure,
)
from portfolio_rebalancer.money import to_decimal
from portfolio_rebalancer.normalization import NormalizedState
from portfolio_rebalancer.numerical import CovarianceResult
from portfolio_rebalancer.relaxation import Relaxation, RelaxationProposal
from portfolio_rebalancer.validation import ValidatedInputs

_MAX_TYPE = {
    "MAX_POSITION_WEIGHT",
    "MAX_SECTOR_WEIGHT",
    "MAX_SECTOR_ACTIVE_WEIGHT",
    "MAX_VOLATILITY",
    "MAX_BETA",
    "MAX_TRACKING_ERROR",
    "MAX_TURNOVER",
    "MAX_TRADES",
    "MAX_CASH_WEIGHT",
    "MAX_TOP5_WEIGHT",
    "MAX_FACTOR_EXPOSURE",
    "MAX_REALIZED_GAIN_HKD",
}

_LABELS = {
    "MIN_POSITION_WEIGHT": "{target} at least",
    "MAX_POSITION_WEIGHT": "{target} at or below",
    "MIN_SECTOR_WEIGHT": "{target} sector at least",
    "MAX_SECTOR_WEIGHT": "{target} sector at or below",
    "MAX_SECTOR_ACTIVE_WEIGHT": "{target} sector active weight at most",
    "MIN_EXPECTED_RETURN": "portfolio expected return at least",
    "MAX_VOLATILITY": "portfolio volatility at most",
    "MIN_BETA": "portfolio beta at least",
    "MAX_BETA": "portfolio beta at most",
    "MAX_TRACKING_ERROR": "tracking error at most",
    "MAX_TURNOVER": "one-way turnover at most",
    "MAX_TRADES": "trade count at most",
    "MIN_CASH_WEIGHT": "cash weight at least",
    "MAX_CASH_WEIGHT": "cash weight at most",
    "MAX_TOP5_WEIGHT": "five largest positions at most",
    "MIN_FACTOR_EXPOSURE": "{target} factor exposure at least",
    "MAX_FACTOR_EXPOSURE": "{target} factor exposure at most",
    "MAX_REALIZED_GAIN_HKD": "realized gains at most",
    "EXCLUDE_TICKER": "{target} must not be held",
}


def _quantum(unit: ConstraintUnit | None, weight_quantum: Decimal) -> Decimal:
    """Return the smallest change a limit in this unit can express.

    A trade count is whole, an HKD limit has cents, and a weight has the
    configured reporting precision. A tightening or a proposal that cannot be
    written down in its own unit is not usable by the caller who has to retype
    it, so every adjusted limit moves by at least one quantum.
    """

    if unit is ConstraintUnit.COUNT:
        return Decimal(1)
    if unit is ConstraintUnit.HKD:
        return Decimal("0.01")
    return weight_quantum


@dataclass(frozen=True)
class Check:
    """One constraint's post-trade evidence, in the shape §4.6 requires."""

    constraint_id: str
    description: str
    result: str
    post_trade_value: Decimal | None
    limit: Decimal | None
    buffer: Decimal | None
    unit: ConstraintUnit | None
    evidence: str


@dataclass(frozen=True)
class ComplianceReport:
    """Every stated constraint, re-evaluated from the rounded book."""

    checks: tuple[Check, ...]

    @property
    def all_satisfied(self) -> bool:
        return all(check.result == "PASS" for check in self.checks)

    @property
    def failures(self) -> tuple[Check, ...]:
        return tuple(check for check in self.checks if check.result == "FAIL")

    def diagnostics(self) -> tuple[Diagnostic, ...]:
        return tuple(
            Diagnostic(
                code=ErrorCode.CONSTRAINTS_INFEASIBLE,
                message=(
                    f"post-trade verification: constraint {check.constraint_id} "
                    f"failed after rounding. {check.evidence}"
                    if check.post_trade_value is None or check.limit is None
                    else "post-trade verification: constraint "
                    f"{check.constraint_id} reads {check.post_trade_value} "
                    f"against a limit of {check.limit} after rounding"
                ),
                field_path="structured_constraints",
            )
            for check in self.failures
        )

    def unknown_diagnostics(self) -> tuple[Diagnostic, ...]:
        """Return the §4.0 rule 3 evidence for checks that could not be run.

        A constraint the pre-trade feasibility stage could evaluate but the
        post-trade book cannot is a data problem, not a contradiction, so it
        reports ``DATA_INSUFFICIENT`` rather than ``INFEASIBLE``.
        """

        return tuple(
            Diagnostic(
                code=ErrorCode.CHECK_NOT_RECHECKABLE,
                message=(
                    f"post-trade verification: constraint {check.constraint_id} "
                    f"could not be rechecked after rounding. {check.evidence}"
                ),
                field_path="structured_constraints",
            )
            for check in self.checks
            if check.result == "UNKNOWN"
        )


@dataclass(frozen=True)
class PostTradeState:
    """The rounded book, valued from share counts and the final cash balance."""

    tickers: tuple[str, ...]
    shares: tuple[int, ...]
    values: Mapping[str, Decimal]
    weights: Mapping[str, Decimal]
    cash_hkd: Decimal
    nav_hkd: Decimal
    cash_weight: Decimal

    def weight(self, ticker: str) -> Decimal:
        return self.weights.get(ticker, Decimal(0))


def _aligned_covariance(
    covariance: CovarianceResult,
    tickers: Sequence[str],
) -> np.ndarray:
    """Return the covariance in universe order, by ticker name."""

    position = {ticker: place for place, ticker in enumerate(covariance.tickers)}
    order = [position[ticker] for ticker in tickers]
    return covariance.values[np.ix_(order, order)]


def post_trade_state(
    validated: ValidatedInputs,
    rounded: RoundedPortfolio,
) -> PostTradeState | PipelineFailure:
    """Recompute the book from rounded shares and cash (P3.3a).

    Every figure here is derived from the trade list rather than read from the
    allocator: shares come from the market data prices, cash from today's cash
    plus the sells minus the buys minus the fees, and the fees themselves from
    the published schedule. The allocator's own totals are then compared against
    those derivations, exactly and not within a tolerance — all four are Decimal
    arithmetic over the same inputs, so a difference is a defect and not noise.
    A disagreement means one of the two is wrong, and the one that has to be
    right is this one.
    """

    prices = {
        asset.ticker: to_decimal(asset.price_hkd)
        for asset in validated.market_data.assets
    }
    values = {
        ticker: prices[ticker] * shares
        for ticker, shares in zip(rounded.tickers, rounded.shares, strict=True)
    }
    bought = sum(
        (trade.notional_hkd for trade in rounded.trades if trade.action == "BUY"),
        Decimal(0),
    )
    sold = sum(
        (trade.notional_hkd for trade in rounded.trades if trade.action == "SELL"),
        Decimal(0),
    )
    costs = validated.calculation_config.transaction_costs
    fees = sum(
        (trade_fee(trade.notional_hkd, costs) for trade in rounded.trades),
        Decimal(0),
    )
    start = validated.portfolio_state
    expected_cash = to_decimal(start.cash_hkd) + sold - bought - fees
    nav = sum(values.values(), Decimal(0)) + rounded.cash_hkd

    discrepancies = (
        (
            rounded.cash_hkd != expected_cash,
            "the final cash does not equal today's cash plus the sells minus "
            f"the buys minus the fees ({expected_cash} expected, "
            f"{rounded.cash_hkd} reported)",
        ),
        (
            rounded.fees_hkd != fees,
            f"the reported fees are {rounded.fees_hkd} but the schedule charges "
            f"{fees} on this trade list",
        ),
        (
            rounded.nav_hkd != nav,
            f"the reported total value is {rounded.nav_hkd} but the rounded "
            f"book is worth {nav}",
        ),
    )
    for broken, message in discrepancies:
        if broken:
            return PipelineFailure(
                status="NUMERICAL_ERROR",
                diagnostics=(
                    Diagnostic(
                        code=ErrorCode.BUDGET_IDENTITY_VIOLATED,
                        message=f"post-trade verification: {message}",
                        field_path="proposed_trades",
                    ),
                ),
            )
    if nav <= 0:
        return PipelineFailure(
            status="NUMERICAL_ERROR",
            diagnostics=(
                Diagnostic(
                    code=ErrorCode.BUDGET_IDENTITY_VIOLATED,
                    message=(
                        "post-trade verification: the rounded book has no "
                        "positive total value"
                    ),
                    field_path=None,
                ),
            ),
        )
    return PostTradeState(
        tickers=rounded.tickers,
        shares=rounded.shares,
        values=values,
        weights={ticker: value / nav for ticker, value in values.items()},
        cash_hkd=rounded.cash_hkd,
        nav_hkd=nav,
        cash_weight=rounded.cash_hkd / nav,
    )


def _describe(item: ParsedConstraint) -> str:
    label = _LABELS.get(item.type, item.type)
    text = label.format(target=item.target or "")
    if item.value is None:
        return f"{text.rstrip()}."
    if item.unit is ConstraintUnit.COUNT:
        return f"{text} {item.value} trades."
    if item.unit is ConstraintUnit.HKD:
        return f"{text} HKD {item.value}."
    return f"{text} {item.value}."


def _result(buffer: Decimal | None, tolerance: Decimal) -> str:
    if buffer is None:
        return "UNKNOWN"
    return "PASS" if buffer >= -tolerance else "FAIL"


@dataclass(frozen=True)
class _Facts:
    """Everything the checks read, gathered once per verification."""

    state: PostTradeState
    sectors: Mapping[str, str]
    benchmark: Mapping[str, Decimal] | None
    covariance: CovarianceResult | None
    betas: Mapping[str, Decimal]
    factors: Mapping[str, Mapping[str, float]]
    expected: Mapping[str, float]
    previous: Mapping[str, Decimal]
    previous_cash: Decimal
    trades: tuple[Trade, ...]
    lots: Mapping[str, Sequence[CostLot]]
    prices: Mapping[str, Decimal]
    tolerance: Decimal
    quantum: Decimal
    sale_date: date


def _solve_vector_distance(
    facts: _Facts,
    shift: Mapping[str, Decimal] | None = None,
) -> Decimal | None:
    if facts.covariance is None:
        return None
    matrix = _aligned_covariance(facts.covariance, facts.state.tickers)
    weights = np.array(
        [float(facts.state.weight(ticker)) for ticker in facts.state.tickers]
    )
    if shift is not None:
        weights = weights - np.array(
            [float(shift.get(ticker, Decimal(0))) for ticker in facts.state.tickers]
        )
    variance = float(weights @ matrix @ weights)
    if variance <= 0.0:
        return Decimal(0)
    return Decimal(str(variance**0.5))


def _exposure(facts: _Facts, scores: Mapping[str, Decimal]) -> Decimal:
    return sum(
        (facts.state.weight(ticker) * score for ticker, score in scores.items()),
        Decimal(0),
    )


def _realized_gain(
    facts: _Facts,
) -> Decimal | None:
    """Return the FIFO gain over the rounded sells, or ``None`` if lots are short.

    The cap is on total realized gains, so the figure is the sum over every sell.
    Cost basis comes from the supplied lots in acquisition order; a holding that
    sells more shares than its lots describe is unavailable rather than zero,
    because zero is a number and this is a missing one. The relief itself lives
    in ``gains.fifo_relief`` so the cap and the published summary can never
    disagree about which lot was sold.
    """

    total = Decimal(0)
    sells: dict[str, Decimal] = {}
    for trade in facts.trades:
        if trade.action != "SELL":
            continue
        # Two sells of one ticker are two instructions and both realise; keeping
        # only the last would understate the gain the cap is measured against.
        sells[trade.ticker] = sells.get(trade.ticker, Decimal(0)) + trade.share_count
    for ticker, sold in sells.items():
        rows, shortfall = fifo_relief(
            ticker=ticker,
            sale_shares=int(sold),
            lots=facts.lots.get(ticker, ()),
            price_hkd=facts.prices[ticker],
            sale_date=facts.sale_date,
        )
        if shortfall > 0:
            return None
        total += sum(
            (row.realized_gain_loss_hkd for row in rows),
            Decimal(0),
        )
    return total


def _check(item: ParsedConstraint, facts: _Facts) -> Check:
    state = facts.state
    tolerance = facts.tolerance
    value: Decimal | None = None
    evidence = ""

    if item.type == "EXCLUDE_TICKER":
        excluded = item.target or ""
        held = dict(zip(state.tickers, state.shares, strict=True)).get(excluded, 0)
        observed = state.weight(excluded)
        # A weight that rounds to zero is still a position: "must not be held" is
        # a statement about the share count, and a single lot in a large book can
        # weigh less than the tolerance.
        passed = held == 0
        return Check(
            constraint_id=item.id,
            description=_describe(item),
            result="PASS" if passed else "FAIL",
            post_trade_value=None,
            limit=None,
            buffer=None,
            unit=None,
            evidence=(
                f"{excluded} is held at {held} share(s) after rounding, a weight "
                f"of {observed}; an excluded holding must be absent. "
                "Source: the rounded share counts in proposed_trades, priced from "
                "market_data.assets[].price_hkd."
            ),
        )

    if item.type in {"MIN_POSITION_WEIGHT", "MAX_POSITION_WEIGHT"}:
        value = state.weight(item.target or "")
        evidence = (
            "Post-trade weight recomputed from rounded shares and final cash: "
            f"{state.values.get(item.target or '', Decimal(0))} / {state.nav_hkd}."
        )
    elif item.type in {"MIN_SECTOR_WEIGHT", "MAX_SECTOR_WEIGHT"}:
        members = [t for t in state.tickers if facts.sectors.get(t) == item.target]
        value = sum((state.weight(t) for t in members), Decimal(0))
        evidence = (
            "Sector weight is the sum of its members' post-trade weights "
            f"({', '.join(members) or 'no member'})."
        )
    elif item.type == "MAX_SECTOR_ACTIVE_WEIGHT":
        members = [t for t in state.tickers if facts.sectors.get(t) == item.target]
        actual = sum((state.weight(t) for t in members), Decimal(0))
        if facts.benchmark is None:
            return _unknown(item, "benchmark.weights is absent")
        benchmark = sum(
            (facts.benchmark.get(t, Decimal(0)) for t in members), Decimal(0)
        )
        value = abs(actual - benchmark)
        evidence = (
            f"Active weight is |{actual} - {benchmark}| from the supplied "
            "benchmark weights."
        )
    elif item.type == "MIN_EXPECTED_RETURN":
        missing = [t for t in state.tickers if t not in facts.expected]
        if missing:
            return _unknown(item, "expected_return_annual is absent for a holding")
        value = _exposure(
            facts,
            {t: to_decimal(facts.expected[t]) for t in state.tickers},
        )
        evidence = (
            "Expected return is the weighted sum of supplied asset returns. "
            "Source: market_data.assets[].expected_return_annual, weighted by the "
            "post-trade weights above."
        )
    elif item.type == "MAX_VOLATILITY":
        value = _solve_vector_distance(facts)
        if value is None:
            return _unknown(item, "no covariance matrix was built")
        evidence = (
            "Volatility is sqrt(w' * covariance * w) on post-trade weights. "
            "Source: the covariance built from market_data correlation and "
            "volatility, applied to the rounded weights."
        )
    elif item.type in {"MIN_BETA", "MAX_BETA"}:
        value = _exposure(facts, facts.betas)
        evidence = (
            "Beta is the weighted sum of the asset betas (supplied or "
            "derived). Source: market_data.assets[].beta, or the beta derived "
            "from return_series when omitted, weighted by post-trade weights."
        )
    elif item.type == "MAX_TRACKING_ERROR":
        value = _solve_vector_distance(facts, facts.benchmark)
        if value is None or facts.benchmark is None:
            return _unknown(item, "tracking error needs covariance and a benchmark")
        evidence = (
            "Tracking error is sqrt((w - b)' * covariance * (w - b)) with the "
            "benchmark's implicit cash leg. Source: "
            "portfolio_state.benchmark.weights against the rounded weights."
        )
    elif item.type == "MAX_TURNOVER":
        distance = sum(
            (
                abs(state.weight(t) - facts.previous.get(t, Decimal(0)))
                for t in state.tickers
            ),
            Decimal(0),
        ) + abs(state.cash_weight - facts.previous_cash)
        value = distance / 2
        evidence = (
            "One-way turnover is half the post-trade distance from today's book. "
            "Source: portfolio_state.positions[].shares against the rounded share "
            "counts, cash leg included."
        )
    elif item.type == "MAX_TRADES":
        count = len(facts.trades)
        value = Decimal(count)
        evidence = (
            f"The rounded trade list holds {count} instruction(s). Source: "
            "proposed_trades."
        )
    elif item.type in {"MIN_CASH_WEIGHT", "MAX_CASH_WEIGHT"}:
        value = state.cash_weight
        evidence = (
            f"Cash weight is final cash {state.cash_hkd} / {state.nav_hkd}. "
            "Source: the final cash left by proposed_trades and the fees charged "
            "by calculation_config.transaction_costs."
        )
    elif item.type == "MAX_TOP5_WEIGHT":
        largest = sorted(
            (state.weight(t) for t in state.tickers), reverse=True
        )[:5]
        value = sum(largest, Decimal(0))
        evidence = (
            "The five largest post-trade holding weights, summed. Source: the "
            "rounded share counts, priced from market_data.assets[].price_hkd."
        )
    elif item.type in {"MIN_FACTOR_EXPOSURE", "MAX_FACTOR_EXPOSURE"}:
        factor = item.target or ""
        scores = {
            t: to_decimal(facts.factors[t][factor])
            for t in state.tickers
            if t in facts.factors and factor in facts.factors[t]
        }
        if len(scores) != len(state.tickers):
            return _unknown(item, f"the {factor} score is absent for a holding")
        value = _exposure(facts, scores)
        evidence = (
            f"{factor} exposure is the weighted sum of supplied scores. Source: "
            "market_data.assets[].factor_exposures, weighted by post-trade weights."
        )
    elif item.type == "MAX_REALIZED_GAIN_HKD":
        value = _realized_gain(facts)
        if value is None:
            return _unknown(item, "cost_lots do not cover the shares sold")
        evidence = (
            "FIFO relief over the rounded sells, from the supplied cost lots. "
            "Source: portfolio_state.positions[].cost_lots by acquisition date, "
            "against proposed_trades and market_data.assets[].price_hkd."
        )
    else:
        return _unknown(item, f"{item.type} has no post-trade evaluator")

    limit = item.value
    if limit is None or value is None:
        return _unknown(item, "the constraint carries no numeric limit")
    buffer = limit - value if item.type in _MAX_TYPE else value - limit
    return Check(
        constraint_id=item.id,
        description=_describe(item),
        result=_result(buffer, tolerance),
        post_trade_value=value,
        limit=limit,
        buffer=buffer,
        unit=item.unit,
        evidence=evidence,
    )


def _unknown(item: ParsedConstraint, reason: str) -> Check:
    return Check(
        constraint_id=item.id,
        description=_describe(item),
        result="UNKNOWN",
        post_trade_value=None,
        limit=item.value,
        buffer=None,
        unit=item.unit,
        evidence=f"Not evaluated after rounding: {reason}.",
    )


def _evaluated(
    state: NormalizedState,
    validated: ValidatedInputs,
    constraints: Sequence[ParsedConstraint],
    rounded: RoundedPortfolio,
) -> tuple[PostTradeState, ComplianceReport] | PipelineFailure:
    """Re-derive the rounded book and evaluate every stated constraint on it."""

    rebuilt = post_trade_state(validated, rounded)
    if isinstance(rebuilt, PipelineFailure):
        return rebuilt

    portfolio = state.portfolio
    assets = {asset.ticker: asset for asset in validated.market_data.assets}
    facts = _Facts(
        state=rebuilt,
        sectors=portfolio.universe.sector_by_ticker,
        benchmark=portfolio.universe.benchmark_weights,
        covariance=state.covariance,
        betas={
            ticker: to_decimal(asset.require_beta())
            for ticker, asset in assets.items()
        },
        factors={
            ticker: {
                name: value
                for name, value in asset.factor_exposures.model_dump().items()
                if value is not None
            }
            for ticker, asset in assets.items()
            if asset.factor_exposures is not None
        },
        expected={
            ticker: asset.expected_return_annual
            for ticker, asset in assets.items()
            if asset.expected_return_annual is not None
        },
        previous={
            position.ticker: position.weight for position in portfolio.positions
        },
        previous_cash=portfolio.cash_weight,
        trades=rounded.trades,
        lots={
            position.ticker: position.cost_lots or ()
            for position in validated.portfolio_state.positions
        },
        prices={
            ticker: to_decimal(asset.price_hkd) for ticker, asset in assets.items()
        },
        tolerance=to_decimal(
            validated.calculation_config.numerical_tolerances.constraint
        ),
        quantum=Decimal(1).scaleb(
            -validated.calculation_config.rounding.weight_decimals
        ),
        sale_date=validated.portfolio_state.as_of.date(),
    )
    checks = tuple(
        _check(item, facts)
        for item in sorted(constraints, key=lambda item: canonical_id_key(item.id))
    )
    return rebuilt, ComplianceReport(checks=checks)


def verify(
    state: NormalizedState,
    validated: ValidatedInputs,
    constraints: Sequence[ParsedConstraint],
    rounded: RoundedPortfolio,
) -> ComplianceReport | PipelineFailure:
    """Recheck every stated constraint from the rounded book (P3.3b)."""

    outcome = _evaluated(state, validated, constraints, rounded)
    if isinstance(outcome, PipelineFailure):
        return outcome
    return outcome[1]


# Limits whose tightening cannot change the answer. The continuous program has no
# row for a realised-gain cap, so re-solving with a smaller cap runs the same
# problem and returns the same book; and asking for zero trades answers a
# different request than the one on the table. A failure here is reported rather
# than repaired.
_NO_REPAIR_TYPE = frozenset({"MAX_REALIZED_GAIN_HKD", "MAX_TRADES", "EXCLUDE_TICKER"})
# A cap below zero is not a limit any portfolio can express in these units, so a
# tightening stops at zero instead of being handed to the solver as an
# impossible bound.
_NON_NEGATIVE_TYPE = frozenset(
    {
        "MAX_POSITION_WEIGHT",
        "MAX_SECTOR_WEIGHT",
        "MAX_SECTOR_ACTIVE_WEIGHT",
        "MAX_VOLATILITY",
        "MAX_TRACKING_ERROR",
        "MAX_TURNOVER",
        "MAX_CASH_WEIGHT",
        "MAX_TOP5_WEIGHT",
    }
)


def tightest(
    constraints: Sequence[ParsedConstraint],
    report: ComplianceReport,
    quantum: Decimal,
) -> tuple[ParsedConstraint, ...]:
    """Return the constraint set with every repairable failing limit tightened.

    The tightening is expressed as a replacement value on the failing constraint
    and nothing else, so the repair asks the solver for a slightly less demanding
    portfolio rather than for a different one. When nothing can be tightened the
    input set is returned unchanged, because an empty set would silently solve an
    unconstrained problem and then judge it against the stated limits.
    """

    failures = {
        check.constraint_id: check
        for check in report.failures
        if check.post_trade_value is not None
    }
    tightened: list[ParsedConstraint] = []
    changed = False
    for item in constraints:
        check = failures.get(item.id)
        if (
            check is None
            or item.value is None
            or item.type in _NO_REPAIR_TYPE
            or check.post_trade_value is None
        ):
            tightened.append(item)
            continue
        excess = abs(check.post_trade_value - item.value)
        step = _quantum(item.unit, quantum)
        if item.type in _MAX_TYPE:
            replacement = item.value - excess - step
            if item.type in _NON_NEGATIVE_TYPE:
                replacement = max(replacement, Decimal(0))
        else:
            replacement = item.value + excess + step
        if replacement == item.value:
            tightened.append(item)
            continue
        changed = True
        tightened.append(
            ParsedConstraint(
                id=item.id,
                type=item.type,
                target=item.target,
                value=replacement,
                unit=item.unit,
                source_text=item.source_text,
            )
        )
    return tuple(tightened) if changed else tuple(constraints)


def rounding_proposal(
    report: ComplianceReport,
    quantum: Decimal,
) -> RelaxationProposal:
    """Return the §4.8 proposal for a limit that only whole lots now contradict.

    The smallest change that admits the portfolio which was actually produced is
    that portfolio's own value: relaxing further would admit trades nobody asked
    for, and relaxing less would not admit this one. The basis says exactly that,
    so a reader can see this is a rounding-level proposal rather than the
    continuous search's answer.
    """

    fitted = [check for check in report.failures if check.post_trade_value is not None]
    relaxations: list[Relaxation] = []
    for check in fitted:
        assert check.limit is not None and check.post_trade_value is not None
        # The proposed value is the rounded book's own figure moved one quantum
        # outward, not the figure itself: a limit placed exactly on the observed
        # value leaves the check sitting on its boundary, and a proposal should
        # admit the book rather than tie with it.
        step = _quantum(check.unit, quantum)
        proposed = check.post_trade_value
        if check.post_trade_value < check.limit:
            proposed -= step
        elif check.post_trade_value > check.limit:
            proposed += step
        relaxations.append(
            Relaxation(
                constraint_id=check.constraint_id,
                original_limit=check.limit,
                proposed_limit=proposed,
                unit=check.unit,
                normalised_change=(
                    abs(proposed - check.limit) / abs(check.limit)
                    if check.limit != 0
                    else abs(proposed - check.limit)
                ),
            )
        )
    identifiers = tuple(check.constraint_id for check in report.failures)
    return RelaxationProposal(
        infeasible_constraint_ids=identifiers,
        explanation=(
            "Whole-lot rounding left the post-trade book outside "
            + ", ".join(identifiers)
            + ". The recheck measured this on the rounded shares; whether the "
            "limits themselves conflict is a question for the pre-trade stage, "
            "which passed them."
        ),
        relaxations=tuple(
            sorted(relaxations, key=lambda item: canonical_id_key(item.constraint_id))
        ),
        minimum_relaxation_basis=(
            f"Post-rounding search: {len(identifiers)} check(s) failed. Each "
            "proposed limit is the rounded book's own value moved one reporting "
            "quantum outward — the smallest change that admits the book without "
            "leaving the verdict on a boundary."
        ),
        requires_user_approval=True,
    )


# One repair attempt: the failure a rounding step introduces is at most one
# board lot, so a single less demanding target clears it. A second attempt would
# be a different problem being asked, and the caller is entitled to a verdict.
_MAX_REPAIRS = 1


@dataclass(frozen=True)
class VerifiedProposal:
    """A rounded book that survived the recheck, with the cost of getting there.

    ``book`` is the re-derived post-trade state the checks read. It travels with
    the verdict so Phase 4 measures exactly the book that was verified instead of
    rebuilding it a second time and hoping the two agree.
    """

    rounded: RoundedPortfolio
    report: ComplianceReport
    repairs: int
    book: PostTradeState


@dataclass(frozen=True)
class RepairAbandoned:
    """The stop after the last attempt: a status, no trades, and a proposal."""

    failure: PipelineFailure
    proposal: RelaxationProposal | None


def verify_with_repair(
    state: NormalizedState,
    validated: ValidatedInputs,
    constraints: Sequence[ParsedConstraint],
    resolve: Callable[
        [tuple[ParsedConstraint, ...]],
        RoundedPortfolio | PipelineFailure,
    ],
    *,
    repairs: int = _MAX_REPAIRS,
) -> VerifiedProposal | RepairAbandoned | PipelineFailure:
    """Verify the rounded book, retrying once with tightened limits (P3.3c).

    ``resolve`` re-runs the whole chain — continuous problem and discrete
    allocation — for a candidate limit set, because the tightening has to reach
    the target the integer stage aims at, not only its bounds. Verification
    itself stays independent: it reads the book, never the solver's word.

    The retry tightens a failing limit rather than relaxing it, which is the
    opposite of §4.8. Nothing is being admitted here that the user forbade; the
    second target is asked to leave room for rounding, and the stated limit still
    holds at the end. After the last attempt the book that failed is reported as
    ``INFEASIBLE`` with an empty trade list and a proposal naming its own values.

    The stated limits and the ones being tightened are therefore kept apart: the
    recheck always reads the user's numbers, so a proposal or a verdict is about
    what was asked for rather than about the repair's own scratch values.
    """

    quantum = Decimal(1).scaleb(
        -validated.calculation_config.rounding.weight_decimals
    )
    stated = tuple(constraints)
    asked = stated
    rounded = resolve(asked)
    if isinstance(rounded, PipelineFailure):
        return rounded

    evaluated = _evaluated(state, validated, stated, rounded)
    if isinstance(evaluated, PipelineFailure):
        return evaluated
    book, report = evaluated

    spent = 0
    while not report.all_satisfied:
        # An unevaluable check cannot be repaired by asking for a tighter
        # number, and no attempt would change a set that carries no FAIL.
        if not report.failures or spent >= repairs:
            break
        tighter = tightest(asked, report, quantum)
        if not tighter or tighter == asked:
            break
        retry = resolve(tighter)
        if isinstance(retry, PipelineFailure):
            # The tightened problem is unsolvable, so the first attempt is the
            # evidence of record; a second failure would only add noise.
            break
        asked, rounded, spent = tighter, retry, spent + 1
        rechecked = _evaluated(state, validated, stated, rounded)
        if isinstance(rechecked, PipelineFailure):
            return rechecked
        book, report = rechecked

    if report.all_satisfied:
        return VerifiedProposal(
            rounded=rounded, report=report, repairs=spent, book=book
        )
    if report.failures:
        # The unknowns are carried after the failures rather than dropped: the
        # status is decided by §4.0 rule 2, but a reader is still owed the checks
        # that could not be run.
        return RepairAbandoned(
            failure=PipelineFailure(
                status="INFEASIBLE",
                diagnostics=(
                    *report.diagnostics(),
                    *report.unknown_diagnostics(),
                ),
            ),
            proposal=rounding_proposal(report, quantum),
        )
    return RepairAbandoned(
        failure=PipelineFailure(
            status="DATA_INSUFFICIENT",
            diagnostics=report.unknown_diagnostics(),
        ),
        proposal=None,
    )
