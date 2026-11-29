"""Objective text must canonicalise to the table in Agent.md 3.5."""

from decimal import Decimal

import pytest

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraints import ParsedObjective, parse_objective_text
from portfolio_rebalancer.models import ObjectiveType, PipelineFailure

SECTORS = ("Technology", "Health Care", "Financials")
TICKERS = ("AAA", "BBB", "CCC")


def _parse(text: str) -> ParsedObjective | PipelineFailure:
    return parse_objective_text(text, sector_names=SECTORS, tickers=TICKERS)


def _constraints(text: str) -> list[tuple[str, str | None, Decimal | None, str | None]]:
    result = _parse(text)
    assert isinstance(result, ParsedObjective), result
    return [
        (
            item.type,
            item.target,
            item.value,
            None if item.unit is None else item.unit.value,
        )
        for item in result.constraints
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Keep AAA at least 20%", ("MIN_POSITION_WEIGHT", "AAA", "0.20", "DECIMAL")),
        ("AAA at or below 50%", ("MAX_POSITION_WEIGHT", "AAA", "0.50", "DECIMAL")),
        (
            "Hold Technology at least 10%",
            ("MIN_SECTOR_WEIGHT", "Technology", "0.10", "DECIMAL"),
        ),
        (
            "keep Technology at or below 45% of the portfolio",
            ("MAX_SECTOR_WEIGHT", "Technology", "0.45", "DECIMAL"),
        ),
        (
            "Financials active weight at most 5%",
            ("MAX_SECTOR_ACTIVE_WEIGHT", "Financials", "0.05", "DECIMAL"),
        ),
        (
            "expected return of at least 8%",
            ("MIN_EXPECTED_RETURN", None, "0.08", "DECIMAL"),
        ),
        ("volatility below 15%", ("MAX_VOLATILITY", None, "0.15", "DECIMAL")),
        ("beta at least 0.8", ("MIN_BETA", None, "0.8", "DECIMAL")),
        ("portfolio beta no more than 1.2", ("MAX_BETA", None, "1.2", "DECIMAL")),
        ("tracking error at most 3%", ("MAX_TRACKING_ERROR", None, "0.03", "DECIMAL")),
        ("turnover under 20%", ("MAX_TURNOVER", None, "0.20", "DECIMAL")),
        ("no more than 10 trades", ("MAX_TRADES", None, "10", "COUNT")),
        ("no more than 1 trade", ("MAX_TRADES", None, "1", "COUNT")),
        ("Keep at least 5% in cash", ("MIN_CASH_WEIGHT", None, "0.05", "DECIMAL")),
        ("cash at most 30%", ("MAX_CASH_WEIGHT", None, "0.30", "DECIMAL")),
        ("Top 5 at most 60% in total", ("MAX_TOP5_WEIGHT", None, "0.60", "DECIMAL")),
        (
            "quality factor exposure at least 0.3",
            ("MIN_FACTOR_EXPOSURE", "quality", "0.3", "DECIMAL"),
        ),
        (
            "momentum exposure at most 0.6",
            ("MAX_FACTOR_EXPOSURE", "momentum", "0.6", "DECIMAL"),
        ),
        (
            "realized gains at most HKD 500,000",
            ("MAX_REALIZED_GAIN_HKD", None, "500000", "HKD"),
        ),
        ("exclude 0700.HK", ("EXCLUDE_TICKER", "0700.HK", None, None)),
    ],
)
def test_one_row_per_constraint_type(
    text: str,
    expected: tuple[str, str | None, str | None, str | None],
) -> None:
    constraint_type, target, value, unit = expected

    assert _constraints(text) == [
        (
            constraint_type,
            target,
            None if value is None else Decimal(value),
            unit,
        )
    ]


@pytest.mark.parametrize(
    ("text", "objective"),
    [
        ("Minimize portfolio volatility.", ObjectiveType.MINIMIZE_VOLATILITY),
        ("Maximize the Sharpe ratio", ObjectiveType.MAXIMIZE_SHARPE),
        ("minimise tracking error", ObjectiveType.MINIMIZE_TRACKING_ERROR),
        ("Minimize turnover.", ObjectiveType.MINIMIZE_TURNOVER),
        ("Target a return of 8%.", ObjectiveType.TARGET_RETURN),
    ],
)
def test_objective_phrases(text: str, objective: ObjectiveType) -> None:
    result = _parse(text)

    assert isinstance(result, ParsedObjective)
    assert result.objective_type is objective


def test_target_return_also_creates_the_return_floor() -> None:
    result = _parse("Target a return of 8%.")

    assert isinstance(result, ParsedObjective)
    assert _constraints("Target a return of 8%.") == [
        ("MIN_EXPECTED_RETURN", None, Decimal("0.08"), "DECIMAL")
    ]
    assert result.objective_type is ObjectiveType.TARGET_RETURN


def test_source_text_is_the_whole_clause() -> None:
    result = _parse(
        "Maximize the Sharpe ratio while keeping Technology at or below 45%"
    )

    assert isinstance(result, ParsedObjective)
    assert [item.source_text for item in result.constraints] == [
        "keeping Technology at or below 45%"
    ]


def test_ids_follow_source_order() -> None:
    result = _parse(
        "Keep AAA at least 20% of the portfolio and also keep AAA at no more than 10%."
    )

    assert isinstance(result, ParsedObjective)
    assert [(item.id, item.type, item.value) for item in result.constraints] == [
        ("C1", "MIN_POSITION_WEIGHT", Decimal("0.20")),
        ("C2", "MAX_POSITION_WEIGHT", Decimal("0.10")),
    ]


def test_range_clause_yields_two_constraints_from_one_source() -> None:
    result = _parse("Keep AAA between 5% and 10%.")

    assert isinstance(result, ParsedObjective)
    assert [(item.type, item.value) for item in result.constraints] == [
        ("MIN_POSITION_WEIGHT", Decimal("0.05")),
        ("MAX_POSITION_WEIGHT", Decimal("0.10")),
    ]
    assert len({item.source_text for item in result.constraints}) == 1


def test_dotted_ticker_decimal_and_thousands_separator_survive_segmentation() -> None:
    assert _constraints("Exclude 0700.HK, beta at most 1.2") == [
        ("EXCLUDE_TICKER", "0700.HK", None, None),
        ("MAX_BETA", None, Decimal("1.2"), "DECIMAL"),
    ]
    assert _constraints("realized gains at most HKD 500,000") == [
        ("MAX_REALIZED_GAIN_HKD", None, Decimal("500000"), "HKD")
    ]


def test_explicit_sector_keyword_chooses_the_sector() -> None:
    result = parse_objective_text(
        "Technology sector at most 40%",
        sector_names=SECTORS,
        tickers=("AAA", "TECHNOLOGY"),
    )

    assert isinstance(result, ParsedObjective)
    assert result.constraints[0].type == "MAX_SECTOR_WEIGHT"
    assert result.constraints[0].target == "Technology"


def test_ticker_and_sector_collision_is_rejected() -> None:
    result = parse_objective_text(
        "Technology at most 40%",
        sector_names=SECTORS,
        tickers=("AAA", "TECHNOLOGY"),
    )

    assert isinstance(result, PipelineFailure)
    assert result.status == "INPUT_ERROR"
    assert result.diagnostics[0].code is ErrorCode.UNSUPPORTED_PHRASE
    assert "both a supplied sector and a supplied ticker" in (
        result.diagnostics[0].message
    )


def test_universe_ticker_is_accepted_and_unknown_weight_bound_is_not() -> None:
    assert _constraints("BBB at most 30%") == [
        ("MAX_POSITION_WEIGHT", "BBB", Decimal("0.30"), "DECIMAL")
    ]

    result = _parse("ZZZ at most 30%")

    assert isinstance(result, PipelineFailure)
    assert result.diagnostics[0].code is ErrorCode.UNSUPPORTED_PHRASE


def test_unheld_ticker_may_still_be_excluded() -> None:
    assert _constraints("do not buy ZZZ") == [("EXCLUDE_TICKER", "ZZZ", None, None)]


def test_two_objectives_are_ambiguous() -> None:
    result = _parse("Minimize volatility and maximize the Sharpe ratio")

    assert isinstance(result, PipelineFailure)
    assert result.diagnostics[0].code is ErrorCode.AMBIGUOUS_PHRASE


def test_prose_and_empty_text_are_rejected() -> None:
    for text in ("Please be careful.", "   ...   "):
        result = _parse(text)
        assert isinstance(result, PipelineFailure)
        assert result.diagnostics[0].code is ErrorCode.UNSUPPORTED_PHRASE


def test_unknown_factor_name_is_rejected() -> None:
    result = _parse("profitability factor exposure at least 0.3")

    assert isinstance(result, PipelineFailure)
    assert "six factors" in result.diagnostics[0].message
