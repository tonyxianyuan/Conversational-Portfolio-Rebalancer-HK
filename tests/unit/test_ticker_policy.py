"""Ticker policy: repeats and unpriceable holdings are rejected at exact paths.

The policy is reject-and-locate, never merge: a duplicated position would make
weights ambiguous, and a holding without market data cannot be valued at all.
"""

import copy
import json
from pathlib import Path

import pytest

from portfolio_rebalancer.validation import InputError, validate_inputs

ROOT = Path(__file__).resolve().parents[2]
VALID_DIR = ROOT / "examples" / "valid_minimal"


def _document(name: str) -> dict[str, object]:
    document = json.loads((VALID_DIR / name).read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    return document


def _validate(
    portfolio_state: object,
    market_data: object,
) -> list[tuple[str, str | None]]:
    result = validate_inputs(
        portfolio_state,
        market_data,
        _document("user_objective.json"),
        _document("calculation_config.json"),
    )
    assert isinstance(result, InputError), "the probe should have been rejected"
    return [(error.code, error.field_path) for error in result.errors]


def test_valid_inputs_still_validate() -> None:
    result = validate_inputs(
        _document("portfolio_state.json"),
        _document("market_data.json"),
        _document("user_objective.json"),
        _document("calculation_config.json"),
    )

    assert not isinstance(result, InputError), result


def test_duplicate_position_ticker_is_rejected() -> None:
    portfolio = _document("portfolio_state.json")
    positions = portfolio["positions"]
    assert isinstance(positions, list)
    duplicated = copy.deepcopy(positions[0])
    positions.append(duplicated)
    expected_index = len(positions) - 1

    assert _validate(portfolio, _document("market_data.json")) == [
        ("DUPLICATE_TICKER", f"positions[{expected_index}].ticker")
    ]


def test_duplicate_asset_ticker_is_rejected() -> None:
    market = _document("market_data.json")
    assets = market["assets"]
    assert isinstance(assets, list)
    assets.append(copy.deepcopy(assets[0]))
    expected_index = len(assets) - 1

    assert _validate(_document("portfolio_state.json"), market) == [
        ("DUPLICATE_TICKER", f"assets[{expected_index}].ticker")
    ]


@pytest.mark.parametrize("position_index", [0, 1])
def test_unknown_ticker_is_rejected(position_index: int) -> None:
    portfolio = _document("portfolio_state.json")
    positions = portfolio["positions"]
    assert isinstance(positions, list)
    positions[position_index]["ticker"] = "ZZZ"

    assert _validate(portfolio, _document("market_data.json")) == [
        ("UNKNOWN_TICKER", f"positions[{position_index}].ticker")
    ]
