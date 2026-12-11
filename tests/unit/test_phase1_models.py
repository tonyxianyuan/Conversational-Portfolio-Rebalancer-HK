"""Direct model checks must agree with structural JSON Schema rules."""

import pytest
from pydantic import ValidationError

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.models import (
    CorrelationMatrix90d,
    Diagnostic,
    PortfolioState,
    UserObjective,
    canonical_diagnostics,
    distinct_diagnostics,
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


def _warning(code: ErrorCode, field_path: str | None) -> Diagnostic:
    return Diagnostic(
        code=code,
        message=f"{code.value} at {field_path}",
        field_path=field_path,
    )


def test_dedupe_keeps_the_order_the_producers_ran_in() -> None:
    # One producer emitting a sequence expects the reader to see that sequence,
    # so dedupe alone must not reorder anything.
    items = (
        _warning(ErrorCode.MISSING_BENCHMARK, "benchmark"),
        _warning(ErrorCode.MISSING_FACTOR_EXPOSURE, "market_data.assets"),
        _warning(ErrorCode.MISSING_BENCHMARK, "benchmark"),
    )

    assert distinct_diagnostics(items) == (items[0], items[1])


def test_canonical_order_does_not_depend_on_which_stage_ran_first() -> None:
    # Metrics, gains and normalization are independent producers. Two runs that
    # found the same conditions must not list them differently, or two responses
    # that agree on every fact would not compare equal.
    first = (
        _warning(ErrorCode.MISSING_RETURN_SERIES, "market_data.return_series"),
        _warning(ErrorCode.MISSING_COST_LOT, "portfolio_state.positions[2]"),
        _warning(ErrorCode.MISSING_FACTOR_EXPOSURE, "market_data.assets"),
    )
    second = (first[2], first[0], first[1], first[0])

    assert canonical_diagnostics(first) == canonical_diagnostics(second)


def test_canonical_order_runs_by_code_then_field_path() -> None:
    items = (
        _warning(ErrorCode.MISSING_RETURN_SERIES, "market_data.return_series"),
        _warning(ErrorCode.MISSING_COST_LOT, "portfolio_state.positions[2]"),
        _warning(ErrorCode.MISSING_COST_LOT, "portfolio_state.positions[0]"),
        _warning(ErrorCode.MISSING_COST_LOT, None),
    )

    ordered = [
        (item.code.value, item.field_path) for item in canonical_diagnostics(items)
    ]
    assert ordered == [
        ("MISSING_COST_LOT", None),
        ("MISSING_COST_LOT", "portfolio_state.positions[0]"),
        ("MISSING_COST_LOT", "portfolio_state.positions[2]"),
        ("MISSING_RETURN_SERIES", "market_data.return_series"),
    ]
