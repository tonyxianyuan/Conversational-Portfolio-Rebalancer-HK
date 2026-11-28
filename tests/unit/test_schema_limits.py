"""Counterexamples for the hardened schema limits, generated in memory.

Oversized documents are built from the valid fixtures at test time instead of
being committed as large JSON files, so the repository stays small and every
counterexample is obviously one row past a documented limit.

Every limit listed in ``LIMIT_CASES`` has a generated counterexample that is
rejected for the expected keyword. A limit absent from that mapping is not yet
covered; this module makes no claim about limits it does not list.
"""

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = ROOT / "schemas"
INVALID_DIR = ROOT / "examples" / "invalid_input"
VALID_DIR = ROOT / "examples" / "valid_minimal"

# (input file, schema file) -> expected to be rejected by the schema
REJECTED_CASES = {
    "portfolio_state_unknown_risk_metric.json": "portfolio_state.schema.json",
    "market_data_beta_out_of_range.json": "market_data.schema.json",
    "user_objective_soft_constraint.json": "user_objective.schema.json",
    "calculation_config_annualization_out_of_range.json": (
        "calculation_config.schema.json"
    ),
}


def _validator(schema_filename: str) -> Draft202012Validator:
    schema = json.loads((SCHEMAS_DIR / schema_filename).read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


@pytest.mark.parametrize(
    ("input_file", "schema_file"),
    sorted(REJECTED_CASES.items()),
)
def test_counterexample_is_rejected(input_file: str, schema_file: str) -> None:
    instance = json.loads((INVALID_DIR / input_file).read_text(encoding="utf-8"))
    errors = list(_validator(schema_file).iter_errors(instance))
    assert errors, f"{input_file} should be rejected by {schema_file} but validated"


def _load(example_dir: Path, filename: str) -> dict[str, Any]:
    document = json.loads((example_dir / filename).read_text(encoding="utf-8"))
    assert isinstance(document, dict)
    return document


def _portfolio() -> dict[str, Any]:
    return _load(VALID_DIR, "portfolio_state.json")


def _market() -> dict[str, Any]:
    return _load(VALID_DIR, "market_data.json")


def _positions(count: int) -> dict[str, Any]:
    portfolio = _portfolio()
    template = portfolio["positions"][0]
    portfolio["positions"] = [
        {**copy.deepcopy(template), "ticker": f"T{index:04d}"} for index in range(count)
    ]
    return portfolio


def _cost_lots(count: int) -> dict[str, Any]:
    portfolio = _portfolio()
    template = portfolio["positions"][0]["cost_lots"][0]
    portfolio["positions"][0]["cost_lots"] = [
        {**copy.deepcopy(template), "lot_id": f"LOT-{index:04d}"}
        for index in range(count)
    ]
    return portfolio


def _assets(count: int) -> dict[str, Any]:
    market = _market()
    template = market["assets"][0]
    market["assets"] = [
        {**copy.deepcopy(template), "ticker": f"T{index:04d}"} for index in range(count)
    ]
    return market


def _correlation_tickers(count: int) -> dict[str, Any]:
    market = _market()
    market["correlation_matrix_90d"]["tickers"] = [
        f"T{index:04d}" for index in range(count)
    ]
    return market


def _correlation_rows(count: int) -> dict[str, Any]:
    market = _market()
    template = market["correlation_matrix_90d"]["values"][0]
    market["correlation_matrix_90d"]["values"] = [
        copy.deepcopy(template) for _ in range(count)
    ]
    return market


def _return_rows(count: int) -> dict[str, Any]:
    market = _market()
    template = market["return_series"]["rows"][0]
    market["return_series"]["rows"] = [copy.deepcopy(template) for _ in range(count)]
    return market


def _objective() -> dict[str, Any]:
    return _load(VALID_DIR, "user_objective.json")


def _config() -> dict[str, Any]:
    return _load(VALID_DIR, "calculation_config.json")


def _objective_text(length: int) -> dict[str, Any]:
    objective = _objective()
    objective["text"] = "x" * length
    return objective


def _constraints(count: int) -> dict[str, Any]:
    objective = _objective()
    template = objective["structured_constraints"][0]
    objective["structured_constraints"] = [
        {**copy.deepcopy(template), "id": f"C{index:04d}"} for index in range(count)
    ]
    return objective


def _benchmark_weights(count: int) -> dict[str, Any]:
    portfolio = _portfolio()
    portfolio["benchmark"]["weights"] = {
        f"B{index:04d}": 0.001 for index in range(count)
    }
    return portfolio


def _benchmark_sectors(count: int) -> dict[str, Any]:
    portfolio = _portfolio()
    portfolio["benchmark"]["sector_exposures"] = {
        f"Sector{index:04d}": 0.001 for index in range(count)
    }
    return portfolio


def _annualization(value: int) -> dict[str, Any]:
    config = _config()
    config["annualization_factor"] = value
    return config


def _risk_free(value: float) -> dict[str, Any]:
    config = _config()
    config["risk_free_rate_annual"] = value
    return config


def _money_decimals(value: int) -> dict[str, Any]:
    config = _config()
    config["rounding"]["money_decimals"] = value
    return config


def _stamp_duty(value: float) -> dict[str, Any]:
    config = _config()
    config["transaction_costs"]["stamp_duty_bps"] = value
    return config


def _beta(value: float) -> dict[str, Any]:
    market = _market()
    market["assets"][0]["beta"] = value
    return market


def _volatility(value: float) -> dict[str, Any]:
    market = _market()
    market["assets"][0]["volatility_annual"] = value
    return market


def _spread(value: float) -> dict[str, Any]:
    market = _market()
    market["assets"][0]["spread_bps"] = value
    return market


PS = "portfolio_state.schema.json"
MD = "market_data.schema.json"
UO = "user_objective.schema.json"
CC = "calculation_config.schema.json"

LIMIT_CASES: list[tuple[str, str, str, Callable[[], dict[str, Any]]]] = [
    ("positions-501", PS, "maxItems", lambda: _positions(501)),
    ("cost-lots-201", PS, "maxItems", lambda: _cost_lots(201)),
    ("assets-501", MD, "maxItems", lambda: _assets(501)),
    ("correlation-tickers-501", MD, "maxItems", lambda: _correlation_tickers(501)),
    ("correlation-rows-501", MD, "maxItems", lambda: _correlation_rows(501)),
    ("return-rows-3001", MD, "maxItems", lambda: _return_rows(3001)),
    ("objective-text-2001", UO, "maxLength", lambda: _objective_text(2001)),
    ("constraints-51", UO, "maxItems", lambda: _constraints(51)),
    ("benchmark-weights-501", PS, "maxProperties", lambda: _benchmark_weights(501)),
    ("benchmark-sectors-101", PS, "maxProperties", lambda: _benchmark_sectors(101)),
    ("annualization-0", CC, "minimum", lambda: _annualization(0)),
    ("annualization-367", CC, "maximum", lambda: _annualization(367)),
    ("risk-free-negative-2", CC, "minimum", lambda: _risk_free(-2.0)),
    ("risk-free-2", CC, "maximum", lambda: _risk_free(2.0)),
    ("money-decimals-7", CC, "maximum", lambda: _money_decimals(7)),
    ("stamp-duty-bps-1001", CC, "maximum", lambda: _stamp_duty(1001.0)),
    ("beta-11", MD, "maximum", lambda: _beta(11.0)),
    ("beta-minus-11", MD, "minimum", lambda: _beta(-11.0)),
    ("volatility-5.1", MD, "maximum", lambda: _volatility(5.1)),
    ("spread-bps-1001", MD, "maximum", lambda: _spread(1001.0)),
]


@pytest.mark.parametrize(
    ("schema_file", "expected_keyword", "build"),
    [(schema, keyword, build) for _, schema, keyword, build in LIMIT_CASES],
    ids=[case_id for case_id, _, _, _ in LIMIT_CASES],
)
def test_generated_counterexample_is_rejected_for_the_expected_limit(
    schema_file: str,
    expected_keyword: str,
    build: Callable[[], dict[str, Any]],
) -> None:
    validator = _validator(schema_file)
    keywords = {error.validator for error in validator.iter_errors(build())}
    assert expected_keyword in keywords, (
        f"expected a {expected_keyword} violation, got {sorted(keywords)}"
    )
