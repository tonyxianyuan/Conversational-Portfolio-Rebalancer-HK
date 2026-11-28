"""Direct model checks must agree with structural JSON Schema rules."""

import pytest
from pydantic import ValidationError

from portfolio_rebalancer.models import (
    CorrelationMatrix90d,
    PortfolioState,
    UserObjective,
)


def test_optional_object_field_rejects_explicit_null() -> None:
    with pytest.raises(ValidationError, match="objective_type does not allow"):
        UserObjective.model_validate({"text": "Reduce risk", "objective_type": None})


def test_numeric_constraint_requires_value_and_unit() -> None:
    document = {
        "text": "Limit AAA",
        "structured_constraints": [
            {
                "id": "C1",
                "type": "MAX_POSITION_WEIGHT",
                "target": "AAA",
                "hard": True,
            }
        ],
    }

    with pytest.raises(ValidationError):
        UserObjective.model_validate(document)


def test_exclusion_constraint_uses_its_own_shape() -> None:
    objective = UserObjective.model_validate(
        {
            "text": "Exclude AAA",
            "structured_constraints": [
                {
                    "id": "C1",
                    "type": "EXCLUDE_TICKER",
                    "target": "AAA",
                    "hard": True,
                }
            ],
        }
    )

    assert objective.structured_constraints is not None
    assert objective.structured_constraints[0].target == "AAA"


def test_correlation_tickers_must_be_unique() -> None:
    with pytest.raises(ValidationError, match="unique"):
        CorrelationMatrix90d.model_validate(
            {"tickers": ["AAA", "AAA"], "values": []}
        )


def test_portfolio_timestamp_must_include_a_timezone() -> None:
    document = """
    {
      "schema_version": "1.0.0",
      "as_of": "2026-11-27T21:00:00",
      "base_currency": "HKD",
      "cash_hkd": 0,
      "positions": [{"ticker": "AAA", "shares": 0, "sector": "Technology"}]
    }
    """

    with pytest.raises(ValidationError):
        PortfolioState.model_validate_json(document)
