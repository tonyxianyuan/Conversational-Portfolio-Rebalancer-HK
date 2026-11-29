"""Numeric extraction must read exactly the forms the grammar lists."""

from decimal import Decimal

import pytest

from portfolio_rebalancer.constraints import (
    Span,
    find_hkd_amounts,
    find_percentage_ranges,
    find_percentages,
    find_plain_numbers,
    find_trade_counts,
)


def _assert_spans(text: str, spans: list[Span], raws: list[str]) -> None:
    assert [span.text(text) for span in spans] == raws
    assert all(0 <= span.start < span.end <= len(text) for span in spans)


@pytest.mark.parametrize(
    ("text", "value", "raw"),
    [
        ("hold AAA at least 20% of the portfolio", "0.20", "20%"),
        ("keep Technology at or below 45% of the portfolio", "0.45", "45%"),
        ("cash at most 30 percent", "0.30", "30 percent"),
        ("volatility below 0.5%", "0.005", "0.5%"),
        ("turnover under 100%", "1.00", "100%"),
    ],
)
def test_percentage_forms(text: str, value: str, raw: str) -> None:
    found = find_percentages(text)

    assert len(found) == 1
    assert found[0].value == Decimal(value)
    _assert_spans(text, [found[0].span], [raw])


@pytest.mark.parametrize(
    "text",
    ["-5%", "1,000%", "45 %", "45percent", "no percentage here"],
)
def test_percentage_rejections(text: str) -> None:
    assert find_percentages(text) == ()


@pytest.mark.parametrize(
    ("text", "value", "raw"),
    [
        ("realized gains at most HKD 500,000", "500000", "HKD 500,000"),
        ("cap the gain at HK$1,250.50", "1250.50", "HK$1,250.50"),
        ("limit to hk$ 75 a share", "75", "hk$ 75"),
        ("HKD 500,000. and then stop", "500000", "HKD 500,000"),
    ],
)
def test_hkd_forms(text: str, value: str, raw: str) -> None:
    found = find_hkd_amounts(text)

    assert len(found) == 1
    assert found[0].value == Decimal(value)
    _assert_spans(text, [found[0].span], [raw])


@pytest.mark.parametrize(
    "text",
    ["$500,000", "500,000 HKD", "HKD -500", "HKD 5,00,000", "HKD 500.000,50"],
)
def test_hkd_rejections(text: str) -> None:
    assert find_hkd_amounts(text) == ()


@pytest.mark.parametrize(
    ("text", "value", "raw"),
    [
        ("no more than 10 trades", 10, "10 trades"),
        ("at most 250 trades this quarter", 250, "250 trades"),
        ("no more than 1 trade", 1, "1 trade"),
    ],
)
def test_trade_count_forms(text: str, value: int, raw: str) -> None:
    found = find_trade_counts(text)

    assert len(found) == 1
    assert found[0].value == value
    _assert_spans(text, [found[0].span], [raw])


@pytest.mark.parametrize("text", ["no more than 10.5 trades", "10trades", "10 traders"])
def test_trade_count_rejections(text: str) -> None:
    assert find_trade_counts(text) == ()


@pytest.mark.parametrize(
    ("text", "low", "high", "raw"),
    [
        ("between 5% and 10%", "0.05", "0.10", "between 5% and 10%"),
        (
            "keep it between 20 percent and 30 percent",
            "0.20",
            "0.30",
            "between 20 percent and 30 percent",
        ),
        ("between 20% and 10%", "0.20", "0.10", "between 20% and 10%"),
    ],
)
def test_percentage_range_forms(text: str, low: str, high: str, raw: str) -> None:
    found = find_percentage_ranges(text)

    assert len(found) == 1
    assert (found[0].value.low, found[0].value.high) == (Decimal(low), Decimal(high))
    _assert_spans(text, [found[0].span], [raw])


@pytest.mark.parametrize("text", ["between 5 and 10%", "between 5% to 10%"])
def test_percentage_range_rejections(text: str) -> None:
    assert find_percentage_ranges(text) == ()


@pytest.mark.parametrize(
    ("text", "value", "raw"),
    [
        ("beta at least 0.8", "0.8", "0.8"),
        ("beta no more than 1.2", "1.2", "1.2"),
        ("beta below -0.5", "-0.5", "-0.5"),
        ("quality factor exposure at least 0.3", "0.3", "0.3"),
    ],
)
def test_plain_number_forms(text: str, value: str, raw: str) -> None:
    found = find_plain_numbers(text)

    assert len(found) == 1
    assert found[0].value == Decimal(value)
    _assert_spans(text, [found[0].span], [raw])


@pytest.mark.parametrize(
    "text",
    ["HKD 500,000", "45%", "no more than 10 trades", "between 5% and 10%"],
)
def test_plain_numbers_never_claim_another_form(text: str) -> None:
    assert find_plain_numbers(text) == ()


def test_extractions_keep_source_order() -> None:
    text = "AAA below 20% and BBB above 5%"

    assert [item.value for item in find_percentages(text)] == [
        Decimal("0.20"),
        Decimal("0.05"),
    ]


def test_long_percentage_literal_stays_exact() -> None:
    literal = "0.12345678901234567890123456789012345"

    found = find_percentages(f"{literal}%")

    assert found[0].value == Decimal("0.00" + literal[2:])
    assert str(found[0].value) == "0.0012345678901234567890123456789012345"
