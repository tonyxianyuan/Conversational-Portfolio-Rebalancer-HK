"""Cross-field constraint rules: every type is covered and every probe is rejected.

The probes below are the six shapes the Phase 1 review found validating when they
should not: a non-`COUNT` unit on `MAX_TRADES`, a position constraint without a
target, an unknown factor name, a target on a type that takes none, a fractional
`MAX_TRADES` value, and a lower-case target where a ticker is required.
"""

import json
from pathlib import Path
from typing import get_args

import pytest

from portfolio_rebalancer.constraint_rules import CONSTRAINT_RULES
from portfolio_rebalancer.models import NumericConstraintType
from portfolio_rebalancer.validation import InputError, validate_inputs

ROOT = Path(__file__).resolve().parents[2]
VALID_DIR = ROOT / "examples" / "valid_minimal"


def _load(name: str) -> object:
    return json.loads((VALID_DIR / name).read_text(encoding="utf-8"))


PORTFOLIO_STATE = _load("portfolio_state.json")
MARKET_DATA = _load("market_data.json")
CALCULATION_CONFIG = _load("calculation_config.json")


def _objective_with(constraint: dict[str, object]) -> dict[str, object]:
    return {
        "text": "Keep every exposure inside its approved limit.",
        "objective_type": "MINIMIZE_VOLATILITY",
        "structured_constraints": [constraint],
    }


def _diagnostics(constraint: dict[str, object]) -> list[tuple[str, str | None]]:
    result = validate_inputs(
        PORTFOLIO_STATE,
        MARKET_DATA,
        _objective_with(constraint),
        CALCULATION_CONFIG,
    )
    assert isinstance(result, InputError), "the probe should have been rejected"
    return [(error.code, error.field_path) for error in result.errors]


@pytest.mark.parametrize(
    ("constraint", "expected_code", "expected_path"),
    [
        pytest.param(
            {
                "id": "C1",
                "type": "MAX_TRADES",
                "value": 5,
                "unit": "DECIMAL",
                "hard": True,
            },
            "INVALID_CONSTRAINT_SHAPE",
            "structured_constraints[0].unit",
            id="max-trades-with-decimal-unit",
        ),
        pytest.param(
            {
                "id": "C1",
                "type": "MIN_POSITION_WEIGHT",
                "value": 0.1,
                "unit": "DECIMAL",
                "hard": True,
            },
            "INVALID_CONSTRAINT_SHAPE",
            "structured_constraints[0].target",
            id="position-weight-without-target",
        ),
        pytest.param(
            {
                "id": "C1",
                "type": "MAX_FACTOR_EXPOSURE",
                "target": "not_a_factor",
                "value": 0.2,
                "unit": "DECIMAL",
                "hard": True,
            },
            "INVALID_CONSTRAINT_SHAPE",
            "structured_constraints[0].target",
            id="unknown-factor-name",
        ),
        pytest.param(
            {
                "id": "C1",
                "type": "MAX_TOP5_WEIGHT",
                "target": "AAA",
                "value": 0.6,
                "unit": "DECIMAL",
                "hard": True,
            },
            "INVALID_CONSTRAINT_SHAPE",
            "structured_constraints[0].target",
            id="target-on-a-targetless-type",
        ),
        pytest.param(
            {
                "id": "C1",
                "type": "MAX_TRADES",
                "value": 2.5,
                "unit": "COUNT",
                "hard": True,
            },
            "INVALID_CONSTRAINT_SHAPE",
            "structured_constraints[0].value",
            id="fractional-max-trades",
        ),
        pytest.param(
            {
                "id": "C1",
                "type": "MIN_POSITION_WEIGHT",
                "target": "aaa",
                "value": 0.1,
                "unit": "DECIMAL",
                "hard": True,
            },
            "INVALID_CONSTRAINT_SHAPE",
            "structured_constraints[0].target",
            id="lower-case-ticker-target",
        ),
    ],
)
def test_shape_probe_is_rejected_with_a_precise_path(
    constraint: dict[str, object],
    expected_code: str,
    expected_path: str,
) -> None:
    assert _diagnostics(constraint) == [(expected_code, expected_path)]


def test_every_constraint_type_has_a_rule() -> None:
    numeric_types = set(get_args(NumericConstraintType))
    declared_types = set(CONSTRAINT_RULES)

    assert numeric_types <= declared_types
    assert "EXCLUDE_TICKER" in declared_types
    assert len(declared_types) == len(numeric_types) + 1


def test_valid_constraints_still_pass() -> None:
    valid_constraints: list[dict[str, object]] = [
        {
            "id": "C1",
            "type": "MAX_SECTOR_WEIGHT",
            "target": "Technology",
            "value": 0.45,
            "unit": "DECIMAL",
            "hard": True,
        },
        {
            "id": "C2",
            "type": "MAX_TRADES",
            "value": 12,
            "unit": "COUNT",
            "hard": True,
        },
        {
            "id": "C3",
            "type": "MAX_FACTOR_EXPOSURE",
            "target": "low_volatility",
            "value": 0.3,
            "unit": "DECIMAL",
            "hard": True,
        },
        {
            "id": "C4",
            "type": "MAX_REALIZED_GAIN_HKD",
            "value": 5000.0,
            "unit": "HKD",
            "hard": True,
        },
        {
            "id": "C5",
            "type": "EXCLUDE_TICKER",
            "target": "BBB",
            "hard": True,
        },
    ]

    result = validate_inputs(
        PORTFOLIO_STATE,
        MARKET_DATA,
        {
            "text": "Stay inside every approved limit.",
            "structured_constraints": valid_constraints,
        },
        CALCULATION_CONFIG,
    )

    assert not isinstance(result, InputError), result
