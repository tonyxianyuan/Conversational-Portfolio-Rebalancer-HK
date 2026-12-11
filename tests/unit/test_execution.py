"""Execution planning: funding order, liquidity evidence, and order types.

The fixture trades CCC (900,000 shares of average daily volume) and AAA
(2,500,000), so a 1000-share sale is 0.11% of a day and a 500-share purchase is
0.02% — both comfortably inside the disclosed cutoff.
"""

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from portfolio_rebalancer.api import run_from_files
from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.discrete import RoundedPortfolio, Trade
from portfolio_rebalancer.execution import (
    LIMIT,
    NORMAL,
    THIN,
    UNKNOWN,
    execution_plan,
)
from portfolio_rebalancer.validation import InputError, ValidatedInputs, validate_inputs

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / "examples" / "valid_minimal"
INPUT_FILENAMES = (
    "portfolio_state.json",
    "market_data.json",
    "user_objective.json",
    "calculation_config.json",
)


def _documents() -> dict[str, Any]:
    return {
        name: json.loads((EXAMPLES_DIR / name).read_text(encoding="utf-8"))
        for name in INPUT_FILENAMES
    }


def _validated(documents: dict[str, Any]) -> ValidatedInputs:
    result = validate_inputs(
        portfolio_state=documents["portfolio_state.json"],
        market_data=documents["market_data.json"],
        user_objective=documents["user_objective.json"],
        calculation_config=documents["calculation_config.json"],
    )
    assert not isinstance(result, InputError), result
    return result


def _trade(ticker: str, shares: int, price: float, action: str) -> Trade:
    notional = Decimal(str(price)) * shares
    delta = notional / Decimal("205000")
    return Trade(
        ticker=ticker,
        action=action,
        share_count=shares,
        notional_hkd=notional,
        percent_of_portfolio_delta=delta if action == "BUY" else -delta,
    )


def _with_volume(
    documents: dict[str, Any],
    ticker: str,
    volume: float,
) -> ValidatedInputs:
    """Validate, then force one volume, to test the planner's own guards.

    The document path cannot produce this: a NaN in the JSON is refused as
    ``INVALID_JSON_DOCUMENT`` before validation succeeds. Reaching into the
    validated inputs is the only way to ask what the planner does if a caller
    hands it one anyway.
    """

    validated = _validated(documents)
    assets = tuple(
        asset.model_copy(update={"average_daily_volume_20d": volume})
        if asset.ticker == ticker
        else asset
        for asset in validated.market_data.assets
    )
    return ValidatedInputs(
        portfolio_state=validated.portfolio_state,
        market_data=validated.market_data.model_copy(update={"assets": assets}),
        user_objective=validated.user_objective,
        calculation_config=validated.calculation_config,
    )


def _rounded(trades: tuple[Trade, ...]) -> RoundedPortfolio:
    return RoundedPortfolio(
        tickers=("AAA", "BBB", "CCC"),
        shares=(100, 500, 1000),
        cash_hkd=Decimal("10000"),
        nav_hkd=Decimal("205000"),
        fees_hkd=Decimal(0),
        trades=trades,
    )


def _plan(
    trades: tuple[Trade, ...],
    documents: dict[str, Any] | None = None,
) -> Any:
    return execution_plan(_validated(documents or _documents()), _rounded(trades))


def test_sells_precede_the_buys_they_fund() -> None:
    plan = _plan(
        (
            _trade("AAA", 500, 150.0, "BUY"),
            _trade("CCC", 1000, 80.0, "SELL"),
            _trade("BBB", 100, 200.0, "BUY"),
            _trade("AAA", 200, 150.0, "SELL"),
        )
    )

    assert plan.order_sequence == ("SELL AAA", "SELL CCC", "BUY AAA", "BUY BBB")


def test_a_ticker_appears_once_in_the_sequence() -> None:
    plan = _plan(
        (
            _trade("AAA", 200, 150.0, "SELL"),
            _trade("AAA", 500, 150.0, "BUY"),
        )
    )

    assert plan.order_sequence == ("SELL AAA", "BUY AAA")
    assert len(set(plan.order_sequence)) == len(plan.order_sequence)


def test_a_missing_volume_is_unknown_rather_than_normal() -> None:
    documents = _documents()
    for asset in documents["market_data.json"]["assets"]:
        if asset["ticker"] == "AAA":
            asset.pop("average_daily_volume_20d")

    plan = _plan((_trade("AAA", 500, 150.0, "BUY"),), documents)

    flag = plan.liquidity_flags[0]
    assert flag.flag == UNKNOWN
    assert flag.average_daily_volume_20d is None
    assert flag.trade_to_adv_ratio is None
    assert "missing" in plan.orders[0].reason


def test_a_zero_volume_is_unknown_too() -> None:
    documents = _documents()
    for asset in documents["market_data.json"]["assets"]:
        if asset["ticker"] == "AAA":
            asset["average_daily_volume_20d"] = 0

    plan = _plan((_trade("AAA", 500, 150.0, "BUY"),), documents)

    assert plan.liquidity_flags[0].flag == UNKNOWN


def test_a_non_finite_volume_is_unknown_at_the_planner() -> None:
    # A document carrying NaN is refused before it gets here (see the next
    # test), so this is the planner's own contract rather than a path a caller
    # reaches through the API: execution_plan takes ValidatedInputs, and a NaN
    # volume slips past a "<= 0" test while making every ratio NaN.
    plan = execution_plan(
        _with_volume(_documents(), "AAA", float("nan")),
        _rounded((_trade("AAA", 500, 150.0, "BUY"),)),
    )

    assert plan.liquidity_flags[0].flag == UNKNOWN
    assert plan.liquidity_flags[0].trade_to_adv_ratio is None


def test_a_nan_volume_in_a_document_is_refused_before_the_planner() -> None:
    documents = _documents()
    for asset in documents["market_data.json"]["assets"]:
        if asset["ticker"] == "AAA":
            asset["average_daily_volume_20d"] = float("nan")

    result = validate_inputs(
        portfolio_state=documents["portfolio_state.json"],
        market_data=documents["market_data.json"],
        user_objective=documents["user_objective.json"],
        calculation_config=documents["calculation_config.json"],
    )

    assert isinstance(result, InputError)
    assert result.errors[0].code is ErrorCode.INVALID_JSON_DOCUMENT


def test_a_tiny_but_positive_volume_still_produces_a_publishable_ratio() -> None:
    # 1000 shares against 1e-300 of a day's volume is 1e303 of it. The verdict
    # is obvious; the figure must still be a number, because rounding a value
    # with a large exponent is where a naive quantize raises instead.
    documents = _documents()
    for asset in documents["market_data.json"]["assets"]:
        if asset["ticker"] == "AAA":
            asset["average_daily_volume_20d"] = 1e-300

    plan = _plan((_trade("AAA", 1000, 150.0, "BUY"),), documents)

    flag = plan.liquidity_flags[0]
    assert flag.flag == THIN
    assert flag.trade_to_adv_ratio == 1e303


def test_a_ratio_too_large_to_state_keeps_its_verdict() -> None:
    # 1e-310 of a day's volume is positive but overflows the ratio. The trade is
    # still far above the cutoff, so the flag stands and only the figure is
    # withheld rather than published as infinity.
    documents = _documents()
    for asset in documents["market_data.json"]["assets"]:
        if asset["ticker"] == "AAA":
            asset["average_daily_volume_20d"] = 1e-310

    plan = _plan((_trade("AAA", 1000, 150.0, "BUY"),), documents)

    flag = plan.liquidity_flags[0]
    assert flag.flag == THIN
    assert flag.trade_to_adv_ratio is None
    assert "too large to state" in flag.reason


def test_a_trade_above_the_disclosed_share_of_volume_is_thin() -> None:
    # 300,000 shares against 900,000 of average daily volume is one third of a
    # day, well above the disclosed 10% cutoff.
    plan = _plan((_trade("CCC", 300_000, 80.0, "SELL"),))

    flag = plan.liquidity_flags[0]
    assert flag.flag == THIN
    assert flag.trade_to_adv_ratio == 0.333333
    assert "large relative" in plan.orders[0].reason


def test_a_trade_below_the_cutoff_is_normal() -> None:
    plan = _plan((_trade("CCC", 1000, 80.0, "SELL"),))

    flag = plan.liquidity_flags[0]
    assert flag.flag == NORMAL
    # The ratio is carried at the precision the response publishes, so a reader
    # can reproduce the verdict from the number beside it.
    assert flag.trade_to_adv_ratio == 0.001111


def test_the_flag_is_decided_on_the_ratio_that_is_published() -> None:
    # 100,000,001 shares over a billion of average daily volume is 0.100000001
    # of a day: above the cutoff in exact arithmetic, exactly 0.1 once the
    # published precision is applied. Grading the exact figure would print
    # 0.1 beside a THIN flag, which reads as a contradiction.
    documents = _documents()
    for asset in documents["market_data.json"]["assets"]:
        if asset["ticker"] == "CCC":
            asset["average_daily_volume_20d"] = 1_000_000_000

    plan = _plan((_trade("CCC", 100_000_001, 80.0, "SELL"),), documents)

    flag = plan.liquidity_flags[0]
    assert flag.trade_to_adv_ratio == 0.1
    assert flag.flag == NORMAL


def test_two_trades_in_one_name_are_one_instruction() -> None:
    # The allocator can emit the same action twice for a name. Sequencing it
    # twice would ask for two separate visits to the same order book for no
    # stated reason, so the instruction is one line for the summed shares.
    plan = _plan(
        (
            _trade("AAA", 200, 150.0, "SELL"),
            _trade("AAA", 300, 150.0, "SELL"),
        )
    )

    assert plan.order_sequence == ("SELL AAA",)
    assert len(plan.orders) == len(plan.order_sequence)
    # 500 shares against 2,500,000 of average daily volume, not 200 or 300.
    assert plan.liquidity_flags[0].trade_to_adv_ratio == 0.0002


def test_a_name_bought_and_sold_is_one_instruction_per_side() -> None:
    # Two sides of one name are two instructions, so both appear in the
    # sequence, but they share one volume: both legs go through the same order
    # book, so the liquidity flag covers the shares crossing it either way.
    plan = _plan(
        (
            _trade("AAA", 200, 150.0, "SELL"),
            _trade("AAA", 500, 150.0, "BUY"),
        )
    )

    assert plan.order_sequence == ("SELL AAA", "BUY AAA")
    assert [order.ticker for order in plan.orders] == ["AAA", "AAA"]
    assert len(plan.liquidity_flags) == 1
    assert plan.liquidity_flags[0].trade_to_adv_ratio == 0.00028


def test_the_sequence_and_the_orders_describe_the_same_instructions() -> None:
    plan = _plan(
        (
            _trade("BBB", 100, 200.0, "BUY"),
            _trade("CCC", 1000, 80.0, "SELL"),
            _trade("AAA", 500, 150.0, "BUY"),
        )
    )

    tickers = [entry.split()[1] for entry in plan.order_sequence]
    assert [order.ticker for order in plan.orders] == tickers
    assert [flag.ticker for flag in plan.liquidity_flags] == sorted(tickers)


def test_every_recommendation_is_a_limit_order_without_a_price() -> None:
    plan = _plan(
        (
            _trade("CCC", 1000, 80.0, "SELL"),
            _trade("AAA", 500, 150.0, "BUY"),
        )
    )

    assert {order.recommended_order_type for order in plan.orders} == {LIMIT}
    assert [order.limit_price_hkd for order in plan.orders] == [None, None]
    assert {order.ticker for order in plan.orders} == {"AAA", "CCC"}


def test_human_review_and_the_disclaimer_are_always_present() -> None:
    plan = _plan((_trade("CCC", 1000, 80.0, "SELL"),))

    assert plan.human_review_required is True
    assert "no order was sent" in plan.execution_disclaimer
    assert "nothing" in plan.execution_disclaimer


def test_the_response_publishes_the_plan() -> None:
    response = json.loads(
        run_from_files(
            *[EXAMPLES_DIR / name for name in INPUT_FILENAMES],
            now=datetime(2026, 11, 27, 21, 0, tzinfo=UTC),
        )
    )

    notes = response["execution_notes"]
    assert notes["order_sequence"] == ["SELL CCC", "BUY AAA"]
    assert notes["human_review_required"] is True
    assert {flag["flag"] for flag in notes["liquidity_flags"]} == {NORMAL}
    assert all(order["limit_price_hkd"] is None for order in notes["orders"])
    # Flags are keyed by ticker in name order, and the ratio is published at the
    # configured metric precision rather than at the full binary-float width.
    by_ticker = {flag["ticker"]: flag for flag in notes["liquidity_flags"]}
    assert by_ticker["CCC"]["trade_to_adv_ratio"] == 0.001111
    assert by_ticker["AAA"]["trade_to_adv_ratio"] == 0.0002
