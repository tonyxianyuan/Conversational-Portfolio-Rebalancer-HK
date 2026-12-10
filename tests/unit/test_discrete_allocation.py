"""P3.1e and P3.2: the discrete stage, checked by hand and by brute force.

The mixed-integer program is the easiest place in this project to write a
plausible-looking wrong answer, so the central test does not compare it with
itself: on a two-asset instance small enough to enumerate, every legal
combination of lots is evaluated and the program's objective must equal the
minimum. The rest of the file pins the pieces that enumeration cannot: fee
arithmetic by hand, board-lot legality, the odd-lot rule, determinism, and the
two limits only the integer model can express.
"""

import itertools
import json
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from portfolio_rebalancer.constraints import ParsedConstraint
from portfolio_rebalancer.discrete import (
    RoundedPortfolio,
    allocate,
    trade_fee,
)
from portfolio_rebalancer.models import (
    ConstraintUnit,
    ObjectiveType,
    PipelineFailure,
    TransactionCosts,
)
from portfolio_rebalancer.normalization import NormalizedState, normalize
from portfolio_rebalancer.optimization import ContinuousSolution
from portfolio_rebalancer.validation import ValidatedInputs, validate_inputs

ROOT = Path(__file__).resolve().parents[2]
VALID_DIR = ROOT / "examples" / "valid_minimal"
NOW = datetime(2026, 11, 27, 21, 0, tzinfo=UTC)

# The fixture's own fee schedule, which the hand-checked fee test quotes.
COSTS = TransactionCosts(
    stamp_duty_bps=10.0,
    trading_fee_bps=0.565,
    sfc_levy_bps=0.27,
    frc_levy_bps=0.015,
    other_fee_bps=0.0,
    fixed_hkd_per_trade=0.0,
    min_trade_notional_hkd=0.0,
)


def _document(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((VALID_DIR / name).read_text(encoding="utf-8"))
    return loaded


def _state(
    keep: set[str] | None = None,
    *,
    costs: bool = True,
    shares: dict[str, int] | None = None,
) -> tuple[NormalizedState, ValidatedInputs]:
    keep = keep or {"AAA", "BBB", "CCC"}
    market = _document("market_data.json")
    market["assets"] = [
        asset for asset in market["assets"] if asset["ticker"] in keep
    ]
    matrix = _document("market_data.json")["correlation_matrix_90d"]
    index = [i for i, ticker in enumerate(matrix["tickers"]) if ticker in keep]
    original = matrix["values"]
    market["correlation_matrix_90d"] = {
        "tickers": sorted(keep),
        "values": [[original[i][j] for j in index] for i in index],
    }
    for row in market["return_series"]["rows"]:
        row["returns"] = {
            ticker: value
            for ticker, value in row["returns"].items()
            if ticker in keep
        }

    portfolio = _document("portfolio_state.json")
    portfolio["positions"] = [
        position for position in portfolio["positions"] if position["ticker"] in keep
    ]
    # The fixture's benchmark names tickers this trim removes, and a partial
    # benchmark is a different claim; the allocation does not need one.
    del portfolio["benchmark"]
    for position in portfolio["positions"]:
        if shares and position["ticker"] in shares:
            position["shares"] = shares[position["ticker"]]

    config = _document("calculation_config.json")
    if not costs:
        del config["transaction_costs"]
    validated = validate_inputs(
        portfolio,
        market,
        _document("user_objective.json"),
        config,
    )
    assert isinstance(validated, ValidatedInputs), validated
    state = normalize(validated, now=NOW)
    assert isinstance(state, NormalizedState), state
    return state, validated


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


def _target(
    state: NormalizedState,
    weights: list[float],
) -> ContinuousSolution:
    return ContinuousSolution(
        objective=ObjectiveType.MINIMIZE_VOLATILITY,
        tickers=state.portfolio.universe.tickers,
        weights=np.array(weights, dtype=np.float64),
        cash_weight=1.0 - sum(weights),
        solver="CLARABEL",
        method="test",
    )


def _allocate(
    state: NormalizedState,
    validated: ValidatedInputs,
    weights: list[float],
    constraints: list[ParsedConstraint] | None = None,
) -> RoundedPortfolio:
    outcome = allocate(state, validated, _target(state, weights), constraints or [])
    assert isinstance(outcome, RoundedPortfolio), outcome
    return outcome


def test_fee_arithmetic_matches_the_hand_calculation() -> None:
    """HKD 15,000: stamp 15.00, trading 0.85, SFC 0.41, AFRC 0.02."""

    assert trade_fee(Decimal("15000"), COSTS) == Decimal("16.28")


def test_stamp_duty_rounds_up_and_the_levies_round_to_the_cent() -> None:
    """HKD 1,001: stamp 1.001 -> 2.00; trading 0.0566 -> 0.06; SFC 0.03;
    AFRC 0.0015 -> 0.00."""

    assert trade_fee(Decimal("1001"), COSTS) == Decimal("2.09")


def test_no_cost_configuration_means_no_fees() -> None:
    assert trade_fee(Decimal("15000"), None) == Decimal(0)


def _brute_force(
    state: NormalizedState,
    validated: ValidatedInputs,
    target: list[float],
    *,
    with_fees: bool = False,
    cash_floor: float = 0.0,
) -> Decimal:
    """Return the smallest total dollar deviation over every legal lot choice."""

    portfolio = state.portfolio
    tickers = portfolio.universe.tickers
    assets = {asset.ticker: asset for asset in validated.market_data.assets}
    held = {position.ticker: position.shares for position in portfolio.positions}
    budget = float(portfolio.nav_hkd)
    cash = float(portfolio.cash_hkd)

    ranges: list[list[tuple[int, int, int]]] = []
    for ticker in tickers:
        price = assets[ticker].price_hkd
        lot = assets[ticker].board_lot_size
        shares = held.get(ticker, 0)
        whole, odd = divmod(shares, lot)
        affordable = int(budget / (price * lot))
        ranges.append(
            [
                (bought, sold, odd_flag)
                for bought in range(affordable + 1)
                for sold in range(whole + 1)
                for odd_flag in range(2 if odd else 1)
            ]
        )

    costs = (
        validated.calculation_config.transaction_costs
        if with_fees
        else None
    )

    best = None
    for combination in itertools.product(*ranges):
        deviation = Decimal(0)
        remaining = cash
        fees = Decimal(0)
        for index, ticker in enumerate(tickers):
            price = assets[ticker].price_hkd
            lot = assets[ticker].board_lot_size
            shares = held.get(ticker, 0)
            bought, sold, odd_flag = combination[index]
            after = shares + lot * bought - lot * sold - (shares % lot) * odd_flag
            value = Decimal(after) * Decimal(str(price))
            deviation += abs(value - Decimal(str(target[index] * budget)))
            sold_shares = lot * sold + (shares % lot) * odd_flag
            sold_notional = Decimal(str(price)) * sold_shares
            bought_notional = Decimal(str(price)) * lot * bought
            remaining += float(sold_notional - bought_notional)
            # The fees are what make a purchase cost more than its price, so the
            # enumeration has to pay them too; otherwise it would agree with a
            # program that invents the fee back.
            for notional in (sold_notional, bought_notional):
                if notional > 0:
                    fees += trade_fee(notional, costs)
        remaining -= float(fees)
        if remaining < 0 or remaining < cash_floor * budget:
            continue
        if best is None or deviation < best:
            best = deviation
    assert best is not None
    return best


@pytest.mark.parametrize("costs", [False, True])
def test_a_two_asset_instance_reaches_the_enumerated_optimum(costs: bool) -> None:
    """The only test that can catch a wrong objective: compare with the truth.

    Both runs matter. Without costs the comparison isolates the deviation
    objective; with costs it also checks that a purchase is charged its fee, so
    an inverted sign cannot survive by agreeing with a fee-free enumeration.
    """

    state, validated = _state({"AAA", "BBB"}, costs=costs)
    target = [0.62, 0.30]
    rounded = _allocate(state, validated, target)

    prices = {
        asset.ticker: Decimal(str(asset.price_hkd))
        for asset in validated.market_data.assets
    }
    nav = state.portfolio.nav_hkd
    achieved = sum(
        (
            abs(
                Decimal(shares) * prices[ticker]
                - Decimal(str(target[index] * float(nav)))
            )
            for index, (ticker, shares) in enumerate(
                zip(rounded.tickers, rounded.shares, strict=True)
            )
        ),
        Decimal(0),
    )

    assert achieved == _brute_force(state, validated, target, with_fees=costs)


def test_a_cash_floor_is_priced_with_its_fees() -> None:
    """A floor is a promise about cash, so a purchase has to pay its fee.

    The enumeration keeps only combinations whose post-fee cash clears the
    floor; the program must reach the same deviation with the same floor. A
    purchase that is credited its fee instead of charged it buys one lot too
    many here, which the enumeration cannot do.
    """

    state, validated = _state({"AAA", "BBB"}, costs=True)
    target = [0.97, 0.0]
    floor = 0.05
    limits = [_constraint("C1", "MIN_CASH_WEIGHT", str(floor))]
    rounded = _allocate(state, validated, target, limits)

    prices = {
        asset.ticker: Decimal(str(asset.price_hkd))
        for asset in validated.market_data.assets
    }
    nav = state.portfolio.nav_hkd
    achieved = sum(
        (
            abs(
                Decimal(shares) * prices[ticker]
                - Decimal(str(target[index] * float(nav)))
            )
            for index, (ticker, shares) in enumerate(
                zip(rounded.tickers, rounded.shares, strict=True)
            )
        ),
        Decimal(0),
    )

    assert rounded.cash_hkd >= Decimal(str(floor)) * nav
    assert achieved == _brute_force(
        state, validated, target, with_fees=True, cash_floor=floor
    )


def test_a_buy_is_a_whole_number_of_board_lots() -> None:
    state, validated = _state(costs=False)
    lots = {
        asset.ticker: asset.board_lot_size
        for asset in validated.market_data.assets
    }
    held = {
        position.ticker: position.shares
        for position in state.portfolio.positions
    }

    rounded = _allocate(state, validated, [0.45, 0.45, 0.10])

    for ticker, shares in zip(rounded.tickers, rounded.shares, strict=True):
        if shares > held.get(ticker, 0):
            assert (shares - held.get(ticker, 0)) % lots[ticker] == 0


def test_a_sell_may_liquidate_an_odd_lot_remainder() -> None:
    """A holding of 1,150 shares with a 1,000 lot may only leave as 1,150."""

    state, validated = _state({"CCC"}, costs=False, shares={"CCC": 1150})

    rounded = _allocate(state, validated, [0.0])

    assert rounded.trades[0].ticker == "CCC"
    assert rounded.trades[0].action == "SELL"
    assert rounded.trades[0].share_count == 1150


def test_cash_never_goes_negative_and_the_budget_is_net_of_fees() -> None:
    state, validated = _state()
    rounded = _allocate(state, validated, [0.45, 0.45, 0.10])

    fees = sum(
        (trade_fee(trade.notional_hkd, COSTS) for trade in rounded.trades), Decimal(0)
    )
    assert rounded.cash_hkd >= 0
    assert fees == rounded.fees_hkd
    assert rounded.nav_hkd == state.portfolio.nav_hkd - fees


def test_an_all_in_target_cannot_spend_the_fee_it_owes() -> None:
    """The target says 100% of AAA, but the fee has to come out of the same cash."""

    state, validated = _state({"AAA"}, costs=True)
    rounded = _allocate(state, validated, [1.0])

    assert rounded.cash_hkd >= 0
    # Whatever is left over is less than one more board lot plus its fee.
    price = Decimal(
        str(
            next(
                asset
                for asset in validated.market_data.assets
                if asset.ticker == "AAA"
            ).price_hkd
        )
    )
    assert rounded.cash_hkd < price * 100 + rounded.fees_hkd


def test_repeated_runs_are_identical() -> None:
    state, validated = _state()
    first = _allocate(state, validated, [0.45, 0.45, 0.10])
    second = _allocate(state, validated, [0.45, 0.45, 0.10])

    assert first == second


def test_the_minimum_notional_filter_removes_tiny_trades() -> None:
    state, validated = _state(costs=True)
    config = validated.calculation_config.model_copy(
        update={
            "transaction_costs": COSTS.model_copy(
                update={"min_trade_notional_hkd": 20_000.0}
            )
        }
    )
    validated = replace(validated, calculation_config=config)

    rounded = _allocate(state, validated, [0.45, 0.45, 0.10])

    assert all(trade.notional_hkd >= 20_000 for trade in rounded.trades)


def test_the_top_five_cap_binds_at_whole_lots() -> None:
    state, validated = _state(costs=False)
    rounded = _allocate(
        state,
        validated,
        [0.60, 0.20, 0.20],
        [_constraint("C1", "MAX_TOP5_WEIGHT", "0.55")],
    )

    prices = {
        asset.ticker: Decimal(str(asset.price_hkd))
        for asset in validated.market_data.assets
    }
    values = [
        Decimal(shares) * prices[ticker]
        for ticker, shares in zip(rounded.tickers, rounded.shares, strict=True)
    ]
    top_five = sum(sorted(values, reverse=True)[:5], Decimal(0))
    assert top_five <= Decimal("0.55") * round(rounded.nav_hkd + rounded.fees_hkd)


def test_the_trade_count_limit_caps_the_number_of_orders() -> None:
    state, validated = _state(costs=False)
    rounded = _allocate(
        state,
        validated,
        [0.45, 0.45, 0.10],
        [_constraint("C1", "MAX_TRADES", "1", target=None)],
    )

    assert len(rounded.trades) <= 1


def test_a_whole_lot_problem_that_cannot_be_solved_is_infeasible() -> None:
    """One trade cannot undo two holdings that must both move."""

    state, validated = _state(costs=False)
    outcome = allocate(
        state,
        validated,
        _target(state, [0.30, 0.30, 0.30]),
        [
            _constraint("C1", "MAX_TRADES", "1"),
            _constraint("C2", "MAX_POSITION_WEIGHT", "0.10", target="CCC"),
            _constraint("C3", "MAX_POSITION_WEIGHT", "0.10", target="BBB"),
        ],
    )

    assert isinstance(outcome, PipelineFailure)
    assert outcome.status == "INFEASIBLE"
