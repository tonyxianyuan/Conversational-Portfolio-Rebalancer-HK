"""Text and structured constraints must describe the same statements."""

import json

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraints import (
    ParsedObjective,
    check_text_agreement,
    parse_objective_text,
)
from portfolio_rebalancer.models import PipelineFailure, UserObjective

SECTORS = ("Technology", "Health Care", "Financials")
TICKERS = ("AAA", "BBB", "CCC")

AGREEING_TEXT = (
    "Maximize the Sharpe ratio while keeping Technology at or below 45% of the "
    "portfolio and AAA at or below 50%."
)


def _objective(
    text: str,
    *,
    objective_type: str | None = None,
    constraints: list[dict[str, object]] | None = None,
) -> UserObjective:
    payload: dict[str, object] = {"text": text}
    if objective_type is not None:
        payload["objective_type"] = objective_type
    if constraints is not None:
        payload["structured_constraints"] = constraints
    return UserObjective.model_validate_json(json.dumps(payload))


def _parsed(text: str) -> ParsedObjective:
    result = parse_objective_text(text, sector_names=SECTORS, tickers=TICKERS)
    assert isinstance(result, ParsedObjective), result
    return result


def _sector_limit(value: float) -> dict[str, object]:
    return {
        "id": "C1",
        "type": "MAX_SECTOR_WEIGHT",
        "target": "Technology",
        "value": value,
        "unit": "DECIMAL",
        "hard": True,
        "source_text": "keeping Technology at or below 45% of the portfolio",
    }


def _position_limit(value: float) -> dict[str, object]:
    return {
        "id": "C2",
        "type": "MAX_POSITION_WEIGHT",
        "target": "AAA",
        "value": value,
        "unit": "DECIMAL",
        "hard": True,
        "source_text": "AAA at or below 50%",
    }


def test_matching_statements_pass() -> None:
    objective = _objective(
        AGREEING_TEXT,
        objective_type="MAXIMIZE_SHARPE",
        constraints=[_sector_limit(0.45), _position_limit(0.5)],
    )

    assert check_text_agreement(_parsed(AGREEING_TEXT), objective) is None


def test_value_disagreement_cites_both_sources() -> None:
    objective = _objective(
        AGREEING_TEXT,
        objective_type="MAXIMIZE_SHARPE",
        constraints=[_sector_limit(0.40), _position_limit(0.5)],
    )

    result = check_text_agreement(_parsed(AGREEING_TEXT), objective)

    assert isinstance(result, PipelineFailure)
    assert result.status == "INPUT_ERROR"
    assert {error.code for error in result.diagnostics} == {
        ErrorCode.CONSTRAINT_TEXT_MISMATCH
    }
    messages = " ".join(error.message for error in result.diagnostics)
    assert "structured_constraints[0]" in messages
    assert "text constraint C1" in messages


def test_constraint_stated_only_in_the_text_is_rejected() -> None:
    objective = _objective(
        AGREEING_TEXT,
        objective_type="MAXIMIZE_SHARPE",
        constraints=[_sector_limit(0.45)],
    )

    result = check_text_agreement(_parsed(AGREEING_TEXT), objective)

    assert isinstance(result, PipelineFailure)
    assert [error.field_path for error in result.diagnostics] == ["text"]
    assert "C2" in result.diagnostics[0].message


def test_constraint_stated_only_in_structured_form_is_rejected() -> None:
    text = "Keep Technology at or below 45% of the portfolio."
    objective = _objective(
        text,
        constraints=[_sector_limit(0.45), _position_limit(0.5)],
    )

    result = check_text_agreement(_parsed(text), objective)

    assert isinstance(result, PipelineFailure)
    assert [error.field_path for error in result.diagnostics] == [
        "structured_constraints[1]"
    ]


def test_objective_disagreement_is_rejected() -> None:
    objective = _objective(
        AGREEING_TEXT,
        objective_type="MINIMIZE_VOLATILITY",
        constraints=[_sector_limit(0.45), _position_limit(0.5)],
    )

    result = check_text_agreement(_parsed(AGREEING_TEXT), objective)

    assert isinstance(result, PipelineFailure)
    assert result.diagnostics[0].field_path == "objective_type"
    assert "MAXIMIZE_SHARPE" in result.diagnostics[0].message


def test_one_channel_alone_never_conflicts() -> None:
    text_only = _objective(AGREEING_TEXT, objective_type="MAXIMIZE_SHARPE")
    assert check_text_agreement(_parsed(AGREEING_TEXT), text_only) is None

    prose = "Reduce risk within the approved mandate."
    structured_only = _objective(prose, constraints=[_position_limit(0.5)])
    parsed = parse_objective_text(prose, sector_names=SECTORS, tickers=TICKERS)
    assert isinstance(parsed, PipelineFailure), "the prose itself must not parse"
    assert check_text_agreement(ParsedObjective(None, ()), structured_only) is None


def test_decimal_scale_and_duplicates_do_not_conflict() -> None:
    text = "Keep AAA between 5% and 10%."
    objective = _objective(
        text,
        constraints=[
            {
                "id": "C1",
                "type": "MIN_POSITION_WEIGHT",
                "target": "AAA",
                "value": 0.0500,
                "unit": "DECIMAL",
                "hard": True,
            },
            {
                "id": "C2",
                "type": "MAX_POSITION_WEIGHT",
                "target": "AAA",
                "value": 0.1,
                "unit": "DECIMAL",
                "hard": True,
            },
            {
                "id": "C3",
                "type": "MAX_POSITION_WEIGHT",
                "target": "AAA",
                "value": 0.1,
                "unit": "DECIMAL",
                "hard": True,
            },
        ],
    )

    assert check_text_agreement(_parsed(text), objective) is None
