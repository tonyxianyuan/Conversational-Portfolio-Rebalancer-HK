"""Universe construction and benchmark reconciliation.

Each case mutates one document and states the outcome the decision table in
``normalization`` promises, so the table and the code cannot drift apart.
"""

import copy
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from portfolio_rebalancer.models import PipelineFailure
from portfolio_rebalancer.normalization import Universe, build_universe
from portfolio_rebalancer.validation import ValidatedInputs, validate_inputs

ROOT = Path(__file__).resolve().parents[2]
VALID_DIR = ROOT / "examples" / "valid_minimal"


def document(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((VALID_DIR / name).read_text(encoding="utf-8"))
    return loaded


def validated(
    portfolio_state: dict[str, Any] | None = None,
    market_data: dict[str, Any] | None = None,
) -> ValidatedInputs:
    portfolio = portfolio_state or document("portfolio_state.json")
    market = market_data or document("market_data.json")
    result = validate_inputs(
        portfolio,
        market,
        document("user_objective.json"),
        document("calculation_config.json"),
    )
    assert isinstance(result, ValidatedInputs), result
    return result


def as_failure(outcome: object) -> PipelineFailure:
    assert isinstance(outcome, PipelineFailure), outcome
    return outcome


def as_universe(outcome: object) -> Universe:
    assert isinstance(outcome, Universe), outcome
    return outcome


def test_universe_is_sorted_and_carries_the_benchmark() -> None:
    universe = as_universe(build_universe(validated()))

    assert universe.tickers == ("AAA", "BBB", "CCC")
    assert universe.benchmark_weights == {
        "AAA": Decimal("0.4"),
        "BBB": Decimal("0.35"),
        "CCC": Decimal("0.25"),
    }
    assert universe.sector_by_ticker["BBB"] == "Health Care"
    assert universe.warnings == ()


def test_benchmark_weight_on_an_unknown_ticker_is_rejected() -> None:
    portfolio = document("portfolio_state.json")
    portfolio["benchmark"]["weights"] = {"AAA": 0.4, "BBB": 0.35, "ZZZ": 0.25}

    failure = as_failure(build_universe(validated(portfolio)))

    assert failure.status == "INPUT_ERROR"
    assert [error.code for error in failure.diagnostics] == [
        "BENCHMARK_UNKNOWN_TICKER"
    ]
    assert failure.diagnostics[0].field_path == "benchmark.weights"


def test_benchmark_weight_sum_above_one_is_rejected() -> None:
    portfolio = document("portfolio_state.json")
    portfolio["benchmark"]["weights"] = {"AAA": 0.6, "BBB": 0.6}
    del portfolio["benchmark"]["sector_exposures"]

    failure = as_failure(build_universe(validated(portfolio)))

    assert [error.code for error in failure.diagnostics] == [
        "BENCHMARK_WEIGHT_SUM_INVALID"
    ]


def test_sector_rows_that_disagree_are_rejected() -> None:
    portfolio = document("portfolio_state.json")
    portfolio["benchmark"]["sector_exposures"] = {
        "Technology": 0.5,
        "Health Care": 0.35,
        "Financials": 0.25,
    }

    failure = as_failure(build_universe(validated(portfolio)))

    assert [error.code for error in failure.diagnostics] == [
        "BENCHMARK_SECTOR_MISMATCH"
    ]
    assert failure.diagnostics[0].field_path == "benchmark.sector_exposures"


def test_unmappable_benchmark_holding_warns_instead_of_rejecting() -> None:
    market = document("market_data.json")
    market["assets"].append({**copy.deepcopy(market["assets"][0]), "ticker": "DDD"})
    portfolio = document("portfolio_state.json")
    portfolio["benchmark"]["weights"] = {
        "AAA": 0.3,
        "BBB": 0.3,
        "CCC": 0.3,
        "DDD": 0.1,
    }

    universe = as_universe(build_universe(validated(portfolio, market)))

    assert "DDD" in universe.tickers
    assert [warning.code for warning in universe.warnings] == [
        "BENCHMARK_SECTOR_UNRECONCILED"
    ]
    assert universe.warnings[0].field_path == "benchmark.sector_exposures"
    # A warning must not reproduce an input value.
    assert "DDD" not in universe.warnings[0].message


@pytest.mark.parametrize("example", ["valid_minimal", "infeasible_constraints"])
def test_examples_build_a_universe(example: str) -> None:
    example_dir = ROOT / "examples" / example
    result = validate_inputs(
        json.loads((example_dir / "portfolio_state.json").read_text(encoding="utf-8")),
        json.loads((example_dir / "market_data.json").read_text(encoding="utf-8")),
        json.loads((example_dir / "user_objective.json").read_text(encoding="utf-8")),
        json.loads(
            (example_dir / "calculation_config.json").read_text(encoding="utf-8")
        ),
    )
    assert isinstance(result, ValidatedInputs), result

    assert as_universe(build_universe(result)).tickers
