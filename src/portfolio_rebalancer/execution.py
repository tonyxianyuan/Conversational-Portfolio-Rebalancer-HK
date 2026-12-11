"""Execution planning: the order in which the rounded trades could be worked.

Decisions this module owns, fixed here so later stages do not re-litigate them:

==============================  =============================================
Question                        Rule
==============================  =============================================
Sequencing                      every SELL precedes every BUY, each block in
                                ticker order. The order puts sale proceeds
                                ahead of the purchases that may depend on
                                them.
Liquidity                       the trade's shares over the supplied 20-day
                                average daily volume, judged at the precision
                                the response publishes. ``UNKNOWN`` when no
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

**What the sequencing rule does and does not claim.** Ordering the sells first
means the whole of the sale proceeds is offered before the first purchase is
worked, so no buy waits on a release that has not happened. That is a statement
about order, and it is the only one made here. It is not a funding proof. A
sell whose rounded proceeds do not cover its own levies is a net charge rather
than a credit, and a book that begins with less cash than the plan spends can
still run down partway through even with every sell worked first: a sale
settles on its own schedule, not at the moment the instruction is described.

The property that does hold, and the reason the order is still the useful one,
is conditional and easy to check. Given that every sell is a net credit, the
sell block only raises the running balance and the buy block only lowers it,
because each partial sum of the buy notional is at most the whole of it. So the
running balance never falls below the smaller of the opening balance and the
final one. Which of the two is the low point depends on the plan and is not
worth guessing: when the plan spends at least everything the sells raise, the
final balance is the low point; when it does not, the opening balance is, and
the sequence never dips below where it started. What the ordering buys is a
bound of that shape, not an allowance to spend. Neither the credit nor the
settlement timing is assumed; both are stated as inputs the reader can check
against their own fee schedule.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from portfolio_rebalancer.discrete import RoundedPortfolio, Trade
from portfolio_rebalancer.money import round_measured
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


@dataclass(frozen=True)
class _Instruction:
    """One entry of the order sequence: an action on a ticker, and its shares.

    Shares are summed when the allocator emits two trades for the same action
    and ticker, so an instruction is one line the caller can act on. Keeping
    this list as the single source for the sequence, the liquidity flags and
    the order notes is what stops the three from describing different plans.
    """

    action: str
    ticker: str
    share_count: int


def _instructions(trades: Sequence[Trade]) -> tuple[_Instruction, ...]:
    """SELLs first, then BUYs, each block in ticker order, one entry per action.

    A ticker that appears twice for the same action is one instruction for the
    summed shares: sequencing it twice would ask the reader to work the same
    name in the same direction at two points in the day for no stated reason.
    A ticker that is both sold and bought keeps both entries, because those are
    two different instructions and only the ordering rule relates them.
    """

    merged: dict[tuple[str, str], int] = {}
    for trade in trades:
        key = (trade.action, trade.ticker)
        merged[key] = merged.get(key, 0) + trade.share_count
    ordered: list[_Instruction] = []
    for action in ("SELL", "BUY"):
        for ticker in sorted(ticker for act, ticker in merged if act == action):
            ordered.append(
                _Instruction(
                    action=action,
                    ticker=ticker,
                    share_count=merged[(action, ticker)],
                )
            )
    return tuple(ordered)


def _traded_shares(instructions: Sequence[_Instruction]) -> dict[str, int]:
    """Total shares of each ticker crossing the book, in either direction.

    Liquidity is a property of the name, not of a side: a name sold and bought
    back on the same day puts both legs through the same order book, so the
    flags are keyed by ticker over the summed quantity.
    """

    totals: dict[str, int] = {}
    for instruction in instructions:
        totals[instruction.ticker] = (
            totals.get(instruction.ticker, 0) + instruction.share_count
        )
    return totals


def _liquidity(
    ticker: str,
    share_count: int,
    average_daily_volume: float | None,
    metric_decimals: int,
) -> LiquidityFlag:
    if (
        average_daily_volume is None
        or not math.isfinite(average_daily_volume)
        or average_daily_volume <= 0.0
    ):
        return LiquidityFlag(
            ticker=ticker,
            flag=UNKNOWN,
            average_daily_volume_20d=average_daily_volume,
            trade_to_adv_ratio=None,
            reason=(
                "No usable 20-day average daily volume was supplied, so the "
                "share of a day's volume this trade would take is unknown and "
                "the trade is not treated as liquid."
            ),
        )
    ratio = share_count / average_daily_volume
    if not math.isfinite(ratio):
        # The volume is positive but not enough to express the trade as a
        # fraction of it without overflowing. The verdict is unambiguous, so it
        # is stated; the figure is withheld rather than published as infinity.
        return LiquidityFlag(
            ticker=ticker,
            flag=THIN,
            average_daily_volume_20d=average_daily_volume,
            trade_to_adv_ratio=None,
            reason=(
                "The trade is far above the disclosed share of the 20-day "
                "average daily volume, so working it in parts deserves "
                "consideration; the ratio is too large to state."
            ),
        )
    # The test uses the figure the response publishes, not a more precise one,
    # so a ratio printed as exactly the cutoff is graded as being at the cutoff.
    published = round_measured(ratio, metric_decimals)
    if published > THIN_TRADE_TO_ADV:
        return LiquidityFlag(
            ticker=ticker,
            flag=THIN,
            average_daily_volume_20d=average_daily_volume,
            trade_to_adv_ratio=published,
            reason=(
                "The trade exceeds the disclosed share of the 20-day average "
                "daily volume, so working it in parts deserves consideration."
            ),
        )
    return LiquidityFlag(
        ticker=ticker,
        flag=NORMAL,
        average_daily_volume_20d=average_daily_volume,
        trade_to_adv_ratio=published,
        reason=(
            "The trade is within the disclosed share of the 20-day average "
            "daily volume."
        ),
    )


def _order(instruction: _Instruction, flag: LiquidityFlag) -> OrderNote:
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
        ticker=instruction.ticker,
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
    metric_decimals = validated.calculation_config.rounding.metric_decimals
    instructions = _instructions(rounded.trades)
    flags = tuple(
        _liquidity(
            ticker,
            share_count,
            volumes.get(ticker),
            metric_decimals,
        )
        for ticker, share_count in sorted(_traded_shares(instructions).items())
    )
    by_ticker = {flag.ticker: flag for flag in flags}
    return ExecutionPlan(
        order_sequence=tuple(
            f"{instruction.action} {instruction.ticker}"
            for instruction in instructions
        ),
        liquidity_flags=flags,
        orders=tuple(
            _order(instruction, by_ticker[instruction.ticker])
            for instruction in instructions
        ),
        human_review_required=True,
        execution_disclaimer=EXECUTION_DISCLAIMER,
    )
