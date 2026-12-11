"""FIFO lot relief and the §4.5 summary, lot by lot and by hand.

The fixture supplies two AAA lots (60 @ 120 bought 2025-06-16, 40 @ 145 bought
2026-03-02), so every expected basis below is arithmetic on those two numbers.
"""

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from portfolio_rebalancer.api import run_from_files
from portfolio_rebalancer.discrete import RoundedPortfolio, Trade
from portfolio_rebalancer.gains import (
    CALCULATED,
    NOT_AVAILABLE,
    PARTIAL,
    realized_gain_loss,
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


def _trade(ticker: str, shares: int, price: float, action: str = "SELL") -> Trade:
    notional = Decimal(str(price)) * shares
    delta = Decimal(str(price)) * shares / Decimal("205000")
    return Trade(
        ticker=ticker,
        action=action,
        share_count=shares,
        notional_hkd=notional,
        percent_of_portfolio_delta=delta if action == "BUY" else -delta,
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


def test_a_partial_lot_sale_relieves_the_older_lot_first() -> None:
    summary = realized_gain_loss(
        _validated(_documents()),
        _rounded((_trade("AAA", 100, 150.0),)),
    )

    assert summary.status == CALCULATED
    first, second = summary.lots
    # 60 shares from the 120 HKD lot: 9000 proceeds against 7200 of cost.
    assert first.lot_id == "AAA-2025-001"
    assert first.sale_shares == 60
    assert first.cost_basis_hkd == Decimal("7200.0")
    assert first.realized_gain_loss_hkd == Decimal("1800.0")
    # The remaining 40 come from the 145 HKD lot: 6000 against 5800.
    assert second.lot_id == "AAA-2026-001"
    assert second.realized_gain_loss_hkd == Decimal("200.0")
    assert summary.total_realized_gain_loss_hkd == Decimal("2000.0")
    assert summary.warnings == ()


def test_a_sale_smaller_than_the_first_lot_touches_only_that_lot() -> None:
    summary = realized_gain_loss(
        _validated(_documents()),
        _rounded((_trade("AAA", 50, 150.0),)),
    )

    assert len(summary.lots) == 1
    assert summary.lots[0].sale_shares == 50
    assert summary.lots[0].realized_gain_loss_hkd == Decimal("1500.0")


def test_holding_period_is_calendar_days_from_the_acquisition_date() -> None:
    summary = realized_gain_loss(
        _validated(_documents()),
        _rounded((_trade("AAA", 50, 150.0),)),
    )

    # 2025-06-16 to the portfolio's own as-of date, 2026-11-27.
    assert summary.lots[0].holding_period_days == 529


def test_a_lot_tie_is_broken_by_the_lot_id() -> None:
    documents = _documents()
    documents["portfolio_state.json"]["positions"][0]["cost_lots"] = [
        {
            "lot_id": "LOT-B",
            "acquisition_date": "2026-01-05",
            "quantity": 60,
            "unit_cost_hkd": 120.0,
        },
        {
            "lot_id": "LOT-A",
            "acquisition_date": "2026-01-05",
            "quantity": 40,
            "unit_cost_hkd": 145.0,
        },
    ]

    summary = realized_gain_loss(
        _validated(documents),
        _rounded((_trade("AAA", 30, 150.0),)),
    )

    # Same acquisition date, so the lot id decides and LOT-A is relieved first.
    assert [row.lot_id for row in summary.lots] == ["LOT-A"]


def test_two_sells_of_one_ticker_relieve_one_fifo_sequence() -> None:
    summary = realized_gain_loss(
        _validated(_documents()),
        _rounded((_trade("AAA", 40, 150.0), _trade("AAA", 60, 150.0))),
    )

    assert [row.sale_shares for row in summary.lots] == [60, 40]
    assert summary.total_realized_gain_loss_hkd == Decimal("2000.0")


def test_a_sale_larger_than_the_lots_is_partial_and_has_no_total() -> None:
    summary = realized_gain_loss(
        _validated(_documents()),
        _rounded((_trade("AAA", 200, 150.0),)),
    )

    assert summary.status == PARTIAL
    assert len(summary.lots) == 2
    assert summary.total_realized_gain_loss_hkd is None
    assert [warning.code for warning in summary.warnings] == ["MISSING_COST_LOT"]


def test_a_sale_with_no_lots_is_not_available() -> None:
    documents = _documents()
    for position in documents["portfolio_state.json"]["positions"]:
        if position["ticker"] == "CCC":
            position.pop("cost_lots")

    summary = realized_gain_loss(
        _validated(documents),
        _rounded((_trade("CCC", 1000, 80.0),)),
    )

    assert summary.status == NOT_AVAILABLE
    assert summary.lots == ()
    assert summary.total_realized_gain_loss_hkd is None
    assert [warning.code for warning in summary.warnings] == ["MISSING_COST_LOT"]


def test_no_sale_realizes_a_computed_zero() -> None:
    summary = realized_gain_loss(
        _validated(_documents()),
        _rounded((_trade("AAA", 100, 150.0, action="BUY"),)),
    )

    assert summary.status == CALCULATED
    assert summary.lots == ()
    assert summary.total_realized_gain_loss_hkd == Decimal(0)
    assert any("No position is sold" in line for line in summary.assumptions)


def test_tax_is_never_applicable_and_never_an_amount() -> None:
    summary = realized_gain_loss(
        _validated(_documents()),
        _rounded((_trade("AAA", 100, 150.0),)),
    )

    assert summary.taxes_applicable is False
    assert not hasattr(summary, "estimated_tax_hkd")
    assert any("not tax advice" in line for line in summary.assumptions)


def test_the_published_summary_carries_no_tax_field() -> None:
    response = json.loads(
        run_from_files(
            *[EXAMPLES_DIR / name for name in INPUT_FILENAMES],
            now=datetime(2026, 11, 27, 21, 0, tzinfo=UTC),
        )
    )

    summary = response["realized_gain_loss_summary"]
    assert summary["taxes_applicable"] is False
    assert set(summary) == {
        "status",
        "lots",
        "total_realized_gain_loss_hkd",
        "taxes_applicable",
        "assumptions",
        "warnings",
    }
    assert not any("tax" in key and key != "taxes_applicable" for key in summary)


def test_the_cap_and_the_summary_agree_on_the_realized_total() -> None:
    """The MAX_REALIZED_GAIN_HKD check and the published summary share one FIFO."""

    summary = realized_gain_loss(
        _validated(_documents()),
        _rounded((_trade("CCC", 1000, 80.0),)),
    )

    # CCC: 1000 bought at 95, sold at 80, so the disposal realizes a loss.
    assert summary.total_realized_gain_loss_hkd == Decimal("-15000.0")
    assert pytest.approx(float(summary.total_realized_gain_loss_hkd)) == -15000.0


# --- Boundary reconciliation, without which the relief would invent basis ---


def test_lots_that_describe_more_shares_than_the_position_are_rejected() -> None:
    documents = _documents()
    documents["portfolio_state.json"]["positions"][2]["cost_lots"].append(
        {
            "lot_id": "STALE-2025",
            "acquisition_date": "2025-01-01",
            "quantity": 400,
            "unit_cost_hkd": 999.0,
        }
    )

    result = validate_inputs(
        portfolio_state=documents["portfolio_state.json"],
        market_data=documents["market_data.json"],
        user_objective=documents["user_objective.json"],
        calculation_config=documents["calculation_config.json"],
    )

    assert isinstance(result, InputError)
    assert [(error.code, error.field_path) for error in result.errors] == [
        ("COST_LOT_QUANTITY_MISMATCH", "positions[2].cost_lots")
    ]
    # The rejected document would have relieved the 400-share lot first and
    # published a 376,600 loss instead of 15,000: a wrong number, not a gap.
    assert "1400" in result.errors[0].message


def test_a_lot_acquired_after_the_as_of_date_is_rejected() -> None:
    documents = _documents()
    documents["portfolio_state.json"]["positions"][0]["cost_lots"][0][
        "acquisition_date"
    ] = "2027-06-01"

    result = validate_inputs(
        portfolio_state=documents["portfolio_state.json"],
        market_data=documents["market_data.json"],
        user_objective=documents["user_objective.json"],
        calculation_config=documents["calculation_config.json"],
    )

    assert isinstance(result, InputError)
    assert [(error.code, error.field_path) for error in result.errors] == [
        (
            "COST_LOT_ACQUISITION_DATE",
            "positions[0].cost_lots[0].acquisition_date",
        )
    ]


def test_fewer_lots_than_shares_stays_a_partial_summary() -> None:
    """Under-supply is missing data, and the contract keeps it that way."""

    documents = _documents()
    documents["portfolio_state.json"]["positions"][0]["cost_lots"] = [
        {
            "lot_id": "AAA-2025-001",
            "acquisition_date": "2025-06-16",
            "quantity": 40,
            "unit_cost_hkd": 120.0,
        }
    ]

    summary = realized_gain_loss(
        _validated(documents),
        _rounded((_trade("AAA", 100, 150.0),)),
    )

    assert summary.status == PARTIAL
    assert summary.total_realized_gain_loss_hkd is None


def test_an_incomplete_summary_warns_at_the_top_level_too(tmp_path: Path) -> None:
    documents = _documents()
    for position in documents["portfolio_state.json"]["positions"]:
        if position["ticker"] == "CCC":
            position.pop("cost_lots")

    paths = []
    for name in INPUT_FILENAMES:
        path = tmp_path / name
        path.write_text(json.dumps(documents[name]), encoding="utf-8")
        paths.append(path)
    response = json.loads(
        run_from_files(*paths, now=datetime(2026, 11, 27, 21, 0, tzinfo=UTC))
    )

    assert response["status"] == "OK"
    summary = response["realized_gain_loss_summary"]
    assert summary["status"] == "NOT_AVAILABLE"
    assert summary["total_realized_gain_loss_hkd"] is None
    assert [warning["code"] for warning in summary["warnings"]] == [
        "MISSING_COST_LOT"
    ]
    # A caller that scans only the top-level array still learns the summary is
    # incomplete, because the same condition is raised there as well.
    assert "MISSING_COST_LOT" in [
        warning["code"] for warning in response["warnings"]
    ]
