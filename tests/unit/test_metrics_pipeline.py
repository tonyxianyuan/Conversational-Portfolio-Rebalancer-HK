"""Phase 4 metrics on the real pipeline: they must describe the rounded book.

The numbers are re-derived here from the response's own trade list and the
market data, so a metric computed from the continuous target — or from yesterday's
weights by mistake — fails instead of agreeing with itself.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from portfolio_rebalancer.api import run_from_files

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / "examples" / "valid_minimal"
INPUT_FILENAMES = (
    "portfolio_state.json",
    "market_data.json",
    "user_objective.json",
    "calculation_config.json",
)
NOW = datetime(2026, 11, 27, 21, 0, tzinfo=UTC)


def _documents() -> dict[str, Any]:
    return {
        name: json.loads((EXAMPLES_DIR / name).read_text(encoding="utf-8"))
        for name in INPUT_FILENAMES
    }


def _run(documents: dict[str, Any], directory: Path) -> dict[str, Any]:
    paths = []
    for name in INPUT_FILENAMES:
        path = directory / name
        path.write_text(json.dumps(documents[name]), encoding="utf-8")
        paths.append(path)
    response: dict[str, Any] = json.loads(run_from_files(*paths, now=NOW))
    return response


# The two trades of the shipped fixture, costed by hand from the published
# schedule: SELL 80000 = 80.00 stamp + 4.52 trading + 2.16 SFC + 0.12 AFRC, and
# BUY 75000 = 75.00 + 4.24 + 2.03 + 0.11.
SELL_FEE = 86.80
BUY_FEE = 81.38


def _post_book(
    response: dict[str, Any],
    market: dict[str, Any],
) -> tuple[dict[str, float], float]:
    """Rebuild the post-trade holdings and cash from the response's own trades."""

    prices = {asset["ticker"]: asset["price_hkd"] for asset in market["assets"]}
    holdings = {"AAA": 100, "BBB": 500, "CCC": 1000}
    cash = 10000.0
    for trade in response["proposed_trades"]:
        if trade["action"] == "BUY":
            holdings[trade["ticker"]] += trade["share_count"]
            cash -= trade["notional_hkd"] + BUY_FEE
        else:
            holdings[trade["ticker"]] -= trade["share_count"]
            cash += trade["notional_hkd"] - SELL_FEE
    return (
        {ticker: shares * prices[ticker] for ticker, shares in holdings.items()},
        cash,
    )


def _post_weights(response: dict[str, Any], market: dict[str, Any]) -> dict[str, float]:
    values, cash = _post_book(response, market)
    nav = sum(values.values()) + cash
    return {ticker: value / nav for ticker, value in values.items()}


def test_post_metrics_describe_the_rounded_book(tmp_path: Path) -> None:
    documents = _documents()
    response = _run(documents, tmp_path)

    assert response["status"] == "OK"
    weights = _post_weights(response, documents["market_data.json"])
    returns = {
        asset["ticker"]: asset["expected_return_annual"]
        for asset in documents["market_data.json"]["assets"]
    }
    expected = sum(weights[ticker] * returns[ticker] for ticker in weights)

    block = response["pre_post_metrics"]["expected_return"]
    assert block["post"] == pytest.approx(expected, abs=5e-7)
    assert block["delta"] == pytest.approx(block["post"] - block["pre"], abs=1e-6)


def test_every_metric_is_published_with_its_unit(tmp_path: Path) -> None:
    response = _run(_documents(), tmp_path)

    metrics = response["pre_post_metrics"]
    assert set(metrics) == {
        "expected_return",
        "volatility",
        "sharpe_ratio",
        "sortino_ratio",
        "max_drawdown_estimate",
        "tracking_error_vs_benchmark",
        "beta",
        "concentration_risk",
    }
    assert metrics["beta"]["pre"] is not None
    assert all(block["method"] for block in metrics.values())


def test_sector_rows_cover_the_benchmark_sectors(tmp_path: Path) -> None:
    response = _run(_documents(), tmp_path)

    rows = {row["sector"]: row for row in response["sector_exposures_pre_post"]}
    assert set(rows) == {"Financials", "Health Care", "Technology"}
    # The sale liquidates the Financials holding, so the post weight is exactly 0.
    assert rows["Financials"]["post"] == 0.0
    assert rows["Financials"]["delta"] == pytest.approx(-rows["Financials"]["pre"])
    assert rows["Technology"]["post"] == pytest.approx(0.439385, abs=5e-7)


def test_a_missing_return_series_leaves_the_series_metrics_null(tmp_path: Path) -> None:
    documents = _documents()
    documents["market_data.json"].pop("return_series")

    response = _run(documents, tmp_path)

    assert response["status"] == "OK"
    metrics = response["pre_post_metrics"]
    for name in ("sortino_ratio", "max_drawdown_estimate"):
        assert metrics[name]["pre"] is None, name
        assert metrics[name]["post"] is None, name
        assert metrics[name]["delta"] is None, name
        assert "null" in metrics[name]["method"]
    codes = [warning["code"] for warning in response["warnings"]]
    assert codes.count("MISSING_RETURN_SERIES") == 1


def test_a_missing_benchmark_is_reported_once(tmp_path: Path) -> None:
    documents = _documents()
    documents["portfolio_state.json"].pop("benchmark")

    response = _run(documents, tmp_path)

    assert response["status"] == "OK"
    assert response["pre_post_metrics"]["tracking_error_vs_benchmark"]["post"] is None
    for row in response["sector_exposures_pre_post"]:
        assert row["benchmark"] is None
        assert row["post_delta_vs_benchmark"] is None
    codes = [warning["code"] for warning in response["warnings"]]
    # Tracking error and three sector rows share one absence.
    assert codes.count("MISSING_BENCHMARK") == 1


def test_partial_factor_coverage_publishes_a_null_exposure(tmp_path: Path) -> None:
    documents = _documents()
    # CCC is held before the trade and gone after it, so the coverage of the two
    # books differs and only one of them can be complete.
    for asset in documents["market_data.json"]["assets"]:
        if asset["ticker"] == "CCC":
            asset.pop("factor_exposures")
    for position in documents["portfolio_state.json"]["positions"]:
        if position["ticker"] == "CCC":
            position.pop("factor_exposures")

    response = _run(documents, tmp_path)

    growth = response["factor_exposures"]["growth"]
    assert growth["pre"] is None
    # The book minus the unscored CCC weight: 0.951220 - 0.390244.
    assert growth["coverage_pre"] == pytest.approx(0.560976, abs=5e-7)
    assert growth["post"] is not None
    assert growth["delta"] is None
    codes = [warning["code"] for warning in response["warnings"]]
    assert "MISSING_FACTOR_EXPOSURE" in codes


def test_the_published_exposure_is_the_value_the_constraint_checked(
    tmp_path: Path,
) -> None:
    """One number per factor, or the response contradicts itself.

    A ``MAX_FACTOR_EXPOSURE`` limit and the published exposure must be the same
    measurement. When they were not, a book whose growth exposure was 0.253867
    passed a 0.25 limit while the exposure block printed 0.273684 - the caller
    had no way to tell which figure the limit had been applied to. The fixture
    holds cash, which is what used to separate the two bases: the constraint
    summed the weights, the block rescaled by the covered weight.
    """

    documents = _documents()
    objective = documents["user_objective.json"]
    objective["text"] = (
        "Maximize the Sharpe ratio while keeping Technology at or below 45% of "
        "the portfolio, AAA at or below 50%, and growth factor exposure at "
        "most 0.25."
    )
    objective["structured_constraints"].append(
        {
            "id": "C3",
            "type": "MAX_FACTOR_EXPOSURE",
            "target": "growth",
            "value": 0.25,
            "unit": "DECIMAL",
            "hard": True,
            "source_text": "growth factor exposure at most 0.25",
        }
    )

    response = _run(documents, tmp_path)

    assert response["status"] == "OK"
    check = {
        item["constraint_id"]: item
        for item in response["constraint_compliance_check"]["checks"]
    }["C3"]
    growth = response["factor_exposures"]["growth"]
    assert check["post_trade_value"] == growth["post"]
    # The book holds cash, so the covered weight is below one: this is the case
    # where a rescaled exposure and a summed one disagree.
    assert growth["coverage_post"] < 1.0
    # And the verdict is read off that same number.
    assert check["result"] == ("PASS" if growth["post"] <= 0.25 else "FAIL")
