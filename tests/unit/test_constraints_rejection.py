"""Ambiguous and unsupported wording is rejected, never guessed.

Every row of the negative table in Agent.md 3.5 is exercised here. A rejection
must also carry no constraint: the failure mode this guards against is a clause
that is partly understood and then silently dropped, which would return a
proposal missing a limit the client stated.
"""

import pytest

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraints import ParsedObjective, parse_objective_text
from portfolio_rebalancer.models import PipelineFailure

SECTORS = ("Technology", "Health Care", "Financials")
TICKERS = ("AAA", "BBB", "CCC")


def _parse(text: str) -> ParsedObjective | PipelineFailure:
    return parse_objective_text(text, sector_names=SECTORS, tickers=TICKERS)


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("prefer no more than 10% in AAA", ErrorCode.SOFT_CONSTRAINT_UNSUPPORTED),
        ("ideally AAA below 20%", ErrorCode.SOFT_CONSTRAINT_UNSUPPORTED),
        ("try to keep cash at most 20%", ErrorCode.SOFT_CONSTRAINT_UNSUPPORTED),
        ("reduce risk a little", ErrorCode.AMBIGUOUS_PHRASE),
        ("volatility roughly 15%", ErrorCode.AMBIGUOUS_PHRASE),
        ("about 20% in cash", ErrorCode.AMBIGUOUS_PHRASE),
        ("cap AAA at $100,000", ErrorCode.AMBIGUOUS_PHRASE),
        ("Keep AAA between 20% and 10%", ErrorCode.MALFORMED_RANGE),
        ("Sharpe above 1.2", ErrorCode.UNSUPPORTED_PHRASE),
        ("no more than 10.5 trades", ErrorCode.UNSUPPORTED_PHRASE),
        ("Minimieren Sie die Volatilität.", ErrorCode.UNSUPPORTED_PHRASE),
    ],
)
def test_negative_table_rows_are_rejected(text: str, code: ErrorCode) -> None:
    result = _parse(text)

    assert isinstance(result, PipelineFailure)
    assert result.status == "INPUT_ERROR"
    assert [error.code for error in result.diagnostics] == [code]
    assert result.diagnostics[0].field_path == "text"


def test_rejection_never_carries_a_partial_constraint() -> None:
    result = _parse("Keep AAA at most 20% and reduce risk a little")

    assert isinstance(result, PipelineFailure)
    assert not isinstance(result, ParsedObjective)
    assert len(result.diagnostics) == 1


def test_preference_diagnostic_names_the_reason() -> None:
    result = _parse("prefer no more than 10% in AAA")

    assert isinstance(result, PipelineFailure)
    assert "preference" in result.diagnostics[0].message


def test_risk_guard_stays_silent_once_volatility_is_named() -> None:
    # The clause is still unsupported because of its trailing purpose phrase, but
    # the diagnosis must be "no phrase matches", not the ambiguity guard: naming
    # volatility resolves the quantity, even if the sentence says "risk" too.
    result = _parse("keep volatility below 15% to control risk")

    assert isinstance(result, PipelineFailure)
    assert result.diagnostics[0].code is ErrorCode.UNSUPPORTED_PHRASE
    assert "does not name a measurable quantity" not in result.diagnostics[0].message


def test_vague_quantifier_cannot_be_read_as_a_number() -> None:
    result = _parse("turnover approximately 20%")

    assert isinstance(result, PipelineFailure)
    assert result.diagnostics[0].code is ErrorCode.AMBIGUOUS_PHRASE
    assert "no measurable limit" in result.diagnostics[0].message
