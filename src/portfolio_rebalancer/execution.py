"""Execution planning: the order in which the rounded trades could be worked.

Decisions this module owns, fixed here so later stages do not re-litigate them:

==============================  =============================================
Question                        Rule
==============================  =============================================
Sequencing                      every SELL precedes every BUY, each block in
                                ticker order. With the sells settled first the
                                running cash balance never falls below the final
                                one, because each partial sum of the buy
                                notional is at most their total — so no buy can
                                be waiting on money an earlier buy has not yet
                                released.
Liquidity                       the trade's shares over the supplied 20-day
                                average daily volume. ``UNKNOWN`` when no
                                volume is supplied or it is zero, ``THIN`` above
                                ``THIN_TRADE_TO_ADV``, ``NORMAL`` below it. No
                                absent volume is read as liquid.
Order type                      ``LIMIT`` unless an explicit caller policy
                                authorises market orders. The calculation
                                config carries no such policy in this version,
                                so every recommendation is a limit order.
Limit price                     ``null`` unless an authorised pricing rule
                                supplies it. This version has none, so the
                                field states its absence instead of inventing a
                                price from the spread.
Human review                    always required, and the disclaimer says so.
                                Nothing here sends an order or contacts a
                                broker; the module only describes a sequence.
==============================  =============================================
"""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from portfolio_rebalancer.discrete import RoundedPortfolio, Trade
from portfolio_rebalancer.validation import ValidatedInputs

NORMAL = "NORMAL"
THIN = "THIN"
UNKNOWN = "UNKNOWN"
LIMIT = "LIMIT"

# A trade worth more than this share of a day's volume is flagged THIN. The
# cutoff is a disclosed policy, not a guess: it is stated in Agent.md §4.7 so a
# caller can see what the flag means rather than inferring a hidden default.
THIN_TRADE_TO_ADV = 0.10

EXECUTION_DISCLAIMER = (
    "These are recommendations for human review: no order was sent, no broker "
    "was contacted, and nothing in this response executes a trade."
)


@dataclass(frozen=True)
class LiquidityFlag:
    """How much of a day's volume one instruction would consume."""

    ticker: str
    flag: str
    average_daily_volume_20d: float | None
    trade_to_adv_ratio: float | None
    reason: str


@dataclass(frozen=True)
class OrderNote:
    """The order type recommended for one instruction, and why."""

    ticker: str
    recommended_order_type: str
    limit_price_hkd: Decimal | None
    reason: str


@dataclass(frozen=True)
class ExecutionPlan:
    """The §4.7 object: sequence, liquidity evidence, orders, review."""

    order_sequence: tuple[str, ...]
    liquidity_flags: tuple[LiquidityFlag, ...]
    orders: tuple[OrderNote, ...]
    human_review_required: bool
    execution_disclaimer: str


def _sequence(trades: Sequence[Trade]) -> tuple[str, ...]:
    """SELLs first, then BUYs, each block in ticker order, each entry once."""

    sells = sorted(trade.ticker for trade in trades if trade.action == "SELL")
    buys = sorted(trade.ticker for trade in trades if trade.action == "BUY")
    ordered: list[str] = []
    for ticker in sells:
        entry = f"SELL {ticker}"
        if entry not in ordered:
            ordered.append(entry)
    for ticker in buys:
        entry = f"BUY {ticker}"
        if entry not in ordered:
            ordered.append(entry)
    return tuple(ordered)


def _liquidity(
    trade: Trade,
    average_daily_volume: float | None,
) -> LiquidityFlag:
    if average_daily_volume is None or average_daily_volume <= 0.0:
        return LiquidityFlag(
            ticker=trade.ticker,
            flag=UNKNOWN,
            average_daily_volume_20d=average_daily_volume,
            trade_to_adv_ratio=None,
            reason=(
                "No usable 20-day average daily volume was supplied, so the "
                "share of a day's volume this trade would take is unknown and "
                "the trade is not treated as liquid."
            ),
        )
    ratio = trade.share_count / average_daily_volume
    if ratio > THIN_TRADE_TO_ADV:
        return LiquidityFlag(
            ticker=trade.ticker,
            flag=THIN,
            average_daily_volume_20d=average_daily_volume,
            trade_to_adv_ratio=ratio,
            reason=(
                "The trade exceeds the disclosed share of the 20-day average "
                "daily volume, so working it in parts deserves consideration."
            ),
        )
    return LiquidityFlag(
        ticker=trade.ticker,
        flag=NORMAL,
        average_daily_volume_20d=average_daily_volume,
        trade_to_adv_ratio=ratio,
        reason=(
            "The trade is within the disclosed share of the 20-day average "
            "daily volume."
        ),
    )


def _order(trade: Trade, flag: LiquidityFlag) -> OrderNote:
    if flag.flag == THIN:
        reason = (
            "A limit order is recommended because the trade is large relative "
            "to the observed volume, and no caller policy authorises market "
            "orders."
        )
    elif flag.flag == UNKNOWN:
        reason = (
            "A limit order is recommended because liquidity evidence is "
            "missing, and no caller policy authorises market orders."
        )
    else:
        reason = (
            "A limit order is recommended because the supplied prices are "
            "static and no caller policy authorises market orders."
        )
    return OrderNote(
        ticker=trade.ticker,
        recommended_order_type=LIMIT,
        # No authorised pricing rule exists in this version, so a limit price is
        # null rather than a spread-derived guess.
        limit_price_hkd=None,
        reason=reason,
    )


def execution_plan(
    validated: ValidatedInputs,
    rounded: RoundedPortfolio,
) -> ExecutionPlan:
    """Describe how the rounded trades could be worked (P4.3a, P4.3b, P4.3c)."""

    volumes = {
        asset.ticker: asset.average_daily_volume_20d
        for asset in validated.market_data.assets
    }
    trades = tuple(rounded.trades)
    flags = tuple(
        _liquidity(trade, volumes.get(trade.ticker)) for trade in trades
    )
    by_ticker = {flag.ticker: flag for flag in flags}
    return ExecutionPlan(
        order_sequence=_sequence(trades),
        liquidity_flags=flags,
        orders=tuple(
            _order(trade, by_ticker[trade.ticker]) for trade in trades
        ),
        human_review_required=True,
        execution_disclaimer=EXECUTION_DISCLAIMER,
    )
