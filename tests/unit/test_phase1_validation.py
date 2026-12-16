"""Phase 1 boundary validation must produce typed inputs or stable errors."""

import json
from pathlib import Path
from typing import cast

import pytest

from portfolio_rebalancer.validation import (
    InputError,
    ValidatedInputs,
    _pydantic_error_code,
    validate_inputs,
)

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / "examples"
INPUT_FILENAMES = (
    "portfolio_state.json",
    "market_data.json",
    "user_objective.json",
    "calculation_config.json",
)


def _load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _as_dict(value: object) -> dict[str, object]:
    assert isinstance(value, dict)
    return cast("dict[str, object]", value)


def _as_list(value: object) -> list[object]:
    assert isinstance(value, list)
    return cast("list[object]", value)


def _load_example(group: str) -> dict[str, object]:
    return {
        path.stem: _load_json(path)
        for path in (
            EXAMPLES_DIR / group / filename for filename in INPUT_FILENAMES
        )
    }


def test_valid_minimal_returns_typed_inputs() -> None:
    result = validate_inputs(**_load_example("valid_minimal"))

    assert isinstance(result, ValidatedInputs)
    assert result.portfolio_state.cash_hkd == 10000.0
    assert result.portfolio_state.base_currency == "HKD"
    assert [
        asset.board_lot_size for asset in result.market_data.assets
    ] == [100, 500, 1000]


def test_invalid_input_reports_precise_position_field_paths() -> None:
    result = validate_inputs(**_load_example("invalid_input"))

    assert isinstance(result, InputError)
    assert {error.field_path for error in result.errors} == {
        "positions[0].shares",
        "base_currency",
    }
    assert all(error.code for error in result.errors)


def test_soft_constraint_returns_dedicated_stable_error() -> None:
    documents = _load_example("valid_minimal")
    documents["user_objective"] = _load_json(
        EXAMPLES_DIR / "invalid_input" / "user_objective_soft_constraint.json"
    )

    result = validate_inputs(**documents)

    assert isinstance(result, InputError)
    assert len(result.errors) == 1
    error = result.errors[0]
    assert error.code == "SOFT_CONSTRAINT_UNSUPPORTED"
    assert error.field_path == "structured_constraints[0].hard"


@pytest.mark.parametrize(
    ("fixture_name", "document_name", "expected_path"),
    [
        (
            "calculation_config_annualization_out_of_range.json",
            "calculation_config",
            "annualization_factor",
        ),
        (
            "market_data_beta_out_of_range.json",
            "market_data",
            "assets[0].beta",
        ),
        (
            "portfolio_state_unknown_risk_metric.json",
            "portfolio_state",
            "reported_risk_metrics",
        ),
    ],
)
def test_schema_limit_counterexamples_return_input_error(
    fixture_name: str,
    document_name: str,
    expected_path: str,
) -> None:
    documents = _load_example("valid_minimal")
    documents[document_name] = _load_json(EXAMPLES_DIR / "invalid_input" / fixture_name)

    result = validate_inputs(**documents)

    assert isinstance(result, InputError)
    assert expected_path in {error.field_path for error in result.errors}


@pytest.mark.parametrize(
    ("constraint", "expected_code", "expected_path"),
    [
        (
            {
                "id": "C1",
                "type": "MAX_POSITION_WEIGHT",
                "target": "AAA",
                "value": 0.2,
                "unit": "DECIMAL",
                "hard": 1,
            },
            "INVALID_FIELD_VALUE",
            "structured_constraints[0].hard",
        ),
        (
            {
                "id": "C1",
                "type": "UNSUPPORTED_CONSTRAINT",
                "value": 0.2,
                "unit": "DECIMAL",
                "hard": True,
            },
            "INVALID_FIELD_VALUE",
            "structured_constraints[0].type",
        ),
        (
            {
                "id": "C1",
                "type": "MAX_POSITION_WEIGHT",
                "target": "AAA",
                "unit": "DECIMAL",
                "hard": True,
            },
            "REQUIRED_FIELD_MISSING",
            "structured_constraints[0].value",
        ),
    ],
)
def test_oneof_constraint_errors_keep_precise_paths(
    constraint: dict[str, object],
    expected_code: str,
    expected_path: str,
) -> None:
    documents = _load_example("valid_minimal")
    documents["user_objective"] = {
        "text": "Apply a structured constraint",
        "structured_constraints": [constraint],
    }

    result = validate_inputs(**documents)

    assert isinstance(result, InputError)
    assert (expected_code, expected_path) in {
        (error.code, error.field_path) for error in result.errors
    }


def test_integral_floats_are_accepted_where_schema_allows_integers() -> None:
    """JSON Schema treats 100.0 as an integer, so the typed model must too."""

    documents = _load_example("valid_minimal")

    portfolio_state = _as_dict(documents["portfolio_state"])
    first_position = _as_dict(_as_list(portfolio_state["positions"])[0])
    first_position["shares"] = 150.0
    first_lot = _as_dict(_as_list(first_position["cost_lots"])[0])
    first_lot["quantity"] = 60.0

    market_data = _as_dict(documents["market_data"])
    _as_dict(_as_list(market_data["assets"])[0])["board_lot_size"] = 100.0

    config = _as_dict(documents["calculation_config"])
    config["annualization_factor"] = 252.0
    _as_dict(config["data_policy"])["max_input_timestamp_skew_seconds"] = 60.0
    _as_dict(config["rounding"])["money_decimals"] = 2.0
    _as_dict(config["optimization"])["max_iterations"] = 1000.0

    result = validate_inputs(**documents)

    assert isinstance(result, ValidatedInputs)
    position = result.portfolio_state.positions[0]
    assert position.cost_lots is not None
    shares = position.shares
    assert (shares, type(shares)) == (150, int)
    quantity = position.cost_lots[0].quantity
    assert (quantity, type(quantity)) == (60, int)
    lot_size = result.market_data.assets[0].board_lot_size
    assert (lot_size, type(lot_size)) == (100, int)
    factor = result.calculation_config.annualization_factor
    assert (factor, type(factor)) == (252, int)
    skew = result.calculation_config.data_policy.max_input_timestamp_skew_seconds
    assert (skew, type(skew)) == (60, int)
    decimals = result.calculation_config.rounding.money_decimals
    assert (decimals, type(decimals)) == (2, int)
    iterations = result.calculation_config.optimization.max_iterations
    assert (iterations, type(iterations)) == (1000, int)


@pytest.mark.parametrize("shares", [100.5, True, "100"])
def test_non_integral_numbers_are_still_rejected(shares: object) -> None:
    documents = _load_example("valid_minimal")
    portfolio_state = _as_dict(documents["portfolio_state"])
    _as_dict(_as_list(portfolio_state["positions"])[0])["shares"] = shares

    result = validate_inputs(**documents)

    assert isinstance(result, InputError)
    assert "positions[0].shares" in {error.field_path for error in result.errors}


def test_soft_constraint_does_not_mask_other_document_errors() -> None:
    documents = _load_example("valid_minimal")
    documents["user_objective"] = {
        "text": "Reduce risk and cap position weights.",
        "structured_constraints": [
            {
                "id": "C1",
                "type": "MAX_POSITION_WEIGHT",
                "target": "AAA",
                "value": 0.5,
                "unit": "DECIMAL",
                "hard": False,
            },
            {
                "id": "C2",
                "type": "MAX_POSITION_WEIGHT",
                "target": "BBB",
                "value": 0.5,
                "unit": "PERCENT",
                "hard": True,
            },
        ],
    }

    result = validate_inputs(**documents)

    assert isinstance(result, InputError)
    paths = {error.field_path for error in result.errors}
    assert "structured_constraints[0].hard" in paths
    assert any(
        path is not None and path.startswith("structured_constraints[1].")
        for path in paths
    )
    soft = [
        error
        for error in result.errors
        if error.field_path == "structured_constraints[0].hard"
    ]
    assert [error.code for error in soft] == ["SOFT_CONSTRAINT_UNSUPPORTED"]


@pytest.mark.parametrize(
    "error_type",
    [
        "timezone_aware",
        "date_from_datetime_parsing",
        "datetime_from_date_parsing",
        "date_parsing",
        "datetime_parsing",
        "string_pattern_mismatch",
    ],
)
def test_format_error_types_map_to_invalid_field_format(error_type: str) -> None:
    assert _pydantic_error_code(error_type) == "INVALID_FIELD_FORMAT"



def test_map_key_errors_do_not_put_the_client_key_in_the_field_path() -> None:
    documents = _load_example("valid_minimal")
    portfolio = _as_dict(documents["portfolio_state"])
    benchmark = _as_dict(portfolio["benchmark"])
    weights = _as_dict(benchmark["weights"])
    weights["AAA"] = "oops"
    result = validate_inputs(**documents)
    assert isinstance(result, InputError)
    error = next(
        item for item in result.errors if item.field_path == "benchmark.weights"
    )
    assert "oops" in error.message

    documents = _load_example("valid_minimal")
    portfolio = _as_dict(documents["portfolio_state"])
    benchmark = _as_dict(portfolio["benchmark"])
    sector_exposures = _as_dict(benchmark["sector_exposures"])
    sector_exposures["Technology"] = "oops"
    result = validate_inputs(**documents)
    assert isinstance(result, InputError)
    error = next(
        item
        for item in result.errors
        if item.field_path == "benchmark.sector_exposures"
    )
    assert "oops" in error.message

    documents = _load_example("valid_minimal")
    market = _as_dict(documents["market_data"])
    series = _as_dict(market["return_series"])
    rows = _as_list(series["rows"])
    returns = _as_dict(_as_dict(rows[0])["returns"])
    returns["AAA"] = "oops"
    result = validate_inputs(**documents)
    assert isinstance(result, InputError)
    error = next(
        item
        for item in result.errors
        if item.field_path == "return_series.rows[0].returns"
    )
    assert "oops" in error.message
