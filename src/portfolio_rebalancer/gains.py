"""Realized gain and loss on the rounded sells, under Hong Kong rules.

Decisions this module owns, fixed here so later stages do not re-litigate them:

==============================  =============================================
Question                        Rule
==============================  =============================================
Lot relief                      first-in-first-out: the oldest acquisition
                                date is relieved first, and a lot id breaks a
                                tie so two lots bought on one day still relieve
                                in a fixed order.
Proceeds                        the supplied price times the shares sold, gross
                                of transaction costs. The fees are reported on
                                the trade that incurred them; netting them here
                                as well would charge them twice.
Holding period                  calendar days from the lot's acquisition date to
                                the portfolio's own as-of date, which is the day
                                the proposal would be acted on.
Tax                             Hong Kong does not tax capital gains on share
                                disposals, so no tax amount is computed, none is
                                reported as zero, and this summary is not advice.
Missing lots                    ``PARTIAL`` when part of the disposals can be
                                priced and ``NOT_AVAILABLE`` when none can; the
                                total is null rather than a figure that silently
                                covers only the lots that happen to exist.
No disposals                    ``CALCULATED`` with no lots and a total of zero:
                                nothing was sold, so nothing was realized. That
                                zero is computed, not substituted for a gap.
==============================  =============================================

The module reads the rounded book, never the continuous target, and returns an
object rather than a response fragment: rendering belongs to serialization.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.discrete import RoundedPortfolio, Trade
from portfolio_rebalancer.models import CostLot, Diagnostic
from portfolio_rebalancer.money import to_decimal
from portfolio_rebalancer.validation import ValidatedInputs

CALCULATED = "CALCULATED"
PARTIAL = "PARTIAL"
NOT_AVAILABLE = "NOT_AVAILABLE"

ASSUMPTION_FIFO = (
    "Cost basis is the supplied unit cost of each lot, relieved first-in-first-"
    "out by acquisition date and then by lot id."
)
ASSUMPTION_GROSS = (
    "Proceeds are the gross trade notional; the statutory fees charged on each "
    "trade are reported with that trade and are not netted into this summary."
)
ASSUMPTION_NO_TAX = (
    "Hong Kong does not tax capital gains on share disposals, so this summary is "
    "informational and is not tax advice."
)
ASSUMPTION_NO_SALES = (
    "No position is sold, so no lot is relieved and the realized total is zero."
)


@dataclass(frozen=True)
class LotRelief:
    """One lot's share of one sale, with the days it was held."""

    ticker: str
    lot_id: str
    sale_shares: int
    proceeds_hkd: Decimal
    cost_basis_hkd: Decimal
    realized_gain_loss_hkd: Decimal
    holding_period_days: int


@dataclass(frozen=True)
class GainLossSummary:
    """The §4.5 object, as a value rather than a rendered dictionary."""

    status: str
    lots: tuple[LotRelief, ...]
    total_realized_gain_loss_hkd: Decimal | None
    taxes_applicable: bool
    assumptions: tuple[str, ...]
    warnings: tuple[Diagnostic, ...]


def fifo_relief(
    *,
    ticker: str,
    sale_shares: int,
    lots: Sequence[CostLot],
    price_hkd: Decimal,
    sale_date: date,
) -> tuple[tuple[LotRelief, ...], int]:
    """Relieve the oldest lots first and return the rows plus any shortfall.

    A shortfall is shares sold that no supplied lot accounts for. It is returned
    rather than absorbed: the caller decides whether that makes the summary
    partial, and a lot that does not exist cannot supply a cost basis.
    """

    remaining = sale_shares
    rows: list[LotRelief] = []
    for lot in sorted(lots, key=lambda item: (item.acquisition_date, item.lot_id)):
        if remaining <= 0:
            break
        take = min(int(lot.quantity), remaining)
        proceeds = price_hkd * take
        basis = to_decimal(lot.unit_cost_hkd) * take
        rows.append(
            LotRelief(
                ticker=ticker,
                lot_id=lot.lot_id,
                sale_shares=take,
                proceeds_hkd=proceeds,
                cost_basis_hkd=basis,
                realized_gain_loss_hkd=proceeds - basis,
                holding_period_days=(sale_date - lot.acquisition_date).days,
            )
        )
        remaining -= take
    return tuple(rows), remaining


def _sold_shares(trades: Sequence[Trade]) -> dict[str, int]:
    """Total the sells per ticker: two instructions both realize."""

    sold: dict[str, int] = {}
    for trade in trades:
        if trade.action != "SELL":
            continue
        sold[trade.ticker] = sold.get(trade.ticker, 0) + trade.share_count
    return sold


def _missing_lots(*, partial: bool) -> Diagnostic:
    if partial:
        message = (
            "portfolio_state.positions: the supplied cost lots do not cover "
            "every share sold, so part of the realized gain is unavailable"
        )
    else:
        message = (
            "portfolio_state.positions: no supplied cost lots cover the shares "
            "sold, so the realized gain is unavailable"
        )
    return Diagnostic(
        code=ErrorCode.MISSING_COST_LOT,
        message=message,
        field_path="positions",
    )


def realized_gain_loss(
    validated: ValidatedInputs,
    rounded: RoundedPortfolio,
) -> GainLossSummary:
    """Summarize what the rounded sells realize, lot by lot (P4.2a, P4.2b)."""

    sold = _sold_shares(rounded.trades)
    if not sold:
        return GainLossSummary(
            status=CALCULATED,
            lots=(),
            total_realized_gain_loss_hkd=Decimal(0),
            taxes_applicable=False,
            assumptions=(
                ASSUMPTION_FIFO,
                ASSUMPTION_GROSS,
                ASSUMPTION_NO_TAX,
                ASSUMPTION_NO_SALES,
            ),
            warnings=(),
        )

    prices: Mapping[str, Decimal] = {
        asset.ticker: to_decimal(asset.price_hkd)
        for asset in validated.market_data.assets
    }
    lots_by: Mapping[str, Sequence[CostLot]] = {
        position.ticker: position.cost_lots or ()
        for position in validated.portfolio_state.positions
    }
    sale_date = validated.portfolio_state.as_of.date()

    rows: list[LotRelief] = []
    uncovered = False
    for ticker in sorted(sold):
        supplied = lots_by.get(ticker, ())
        if not supplied:
            uncovered = True
            continue
        found, shortfall = fifo_relief(
            ticker=ticker,
            sale_shares=sold[ticker],
            lots=supplied,
            price_hkd=prices[ticker],
            sale_date=sale_date,
        )
        rows.extend(found)
        if shortfall > 0:
            uncovered = True

    if not uncovered:
        return GainLossSummary(
            status=CALCULATED,
            lots=tuple(rows),
            total_realized_gain_loss_hkd=sum(
                (row.realized_gain_loss_hkd for row in rows), Decimal(0)
            ),
            taxes_applicable=False,
            assumptions=(ASSUMPTION_FIFO, ASSUMPTION_GROSS, ASSUMPTION_NO_TAX),
            warnings=(),
        )

    return GainLossSummary(
        status=PARTIAL if rows else NOT_AVAILABLE,
        lots=tuple(rows),
        total_realized_gain_loss_hkd=None,
        taxes_applicable=False,
        assumptions=(ASSUMPTION_FIFO, ASSUMPTION_GROSS, ASSUMPTION_NO_TAX),
        warnings=(_missing_lots(partial=bool(rows)),),
    )
