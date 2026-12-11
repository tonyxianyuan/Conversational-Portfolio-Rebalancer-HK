"""The Decimal boundary must be exact and rounding must be explicit."""

from decimal import Decimal

import pytest

from portfolio_rebalancer.money import (
    round_measured,
    round_money,
    round_weight,
    to_decimal,
)


def test_binary_double_becomes_its_shortest_decimal() -> None:
    assert to_decimal(0.1) == Decimal("0.1")


def test_addition_at_the_boundary_is_exact() -> None:
    assert to_decimal(0.1) + to_decimal(0.2) == Decimal("0.3")


def test_integers_and_strings_are_accepted() -> None:
    assert to_decimal(7) == Decimal("7")
    assert to_decimal("0.30000000000000004") == Decimal("0.30000000000000004")


def test_money_rounds_half_up() -> None:
    assert round_money(Decimal("2.675"), 2) == Decimal("2.68")


def test_money_rounds_away_from_zero_for_losses() -> None:
    assert round_money(Decimal("-2.675"), 2) == Decimal("-2.68")


@pytest.mark.parametrize(
    ("raw", "decimals", "expected"),
    [
        ("1", 2, "1.00"),
        ("1234.5", 0, "1235"),
        ("0.005", 2, "0.01"),
        ("0.004", 2, "0.00"),
    ],
)
def test_money_quantises_to_the_configured_places(
    raw: str,
    decimals: int,
    expected: str,
) -> None:
    assert round_money(Decimal(raw), decimals) == Decimal(expected)


def test_weight_rounds_half_even_at_weight_precision() -> None:
    assert round_weight(Decimal("0.1234567"), 6) == Decimal("0.123457")


def test_a_weight_tie_lands_on_the_even_digit() -> None:
    assert round_weight(Decimal("0.0005"), 3) == Decimal("0.000")


def test_a_money_tie_still_rounds_away_from_zero() -> None:
    assert round_money(Decimal("0.0005"), 3) == Decimal("0.001")


def test_negative_decimals_are_refused() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        round_money(Decimal("1"), -1)


def test_a_measured_statistic_rounds_through_its_shortest_form() -> None:
    # The double nearest 1.0000005 sits a hair above the midpoint, so quantising
    # the raw binary value rounds up to 1.000001. Its shortest decimal form is
    # an exact tie, which half-even sends to the even digit: 1.0 is the number
    # the document meant, and the noise must not become a published digit.
    assert round_measured(1.0000005, 6) == 1.0


def test_a_measured_statistic_rounds_half_even() -> None:
    # A computed statistic follows the statistician's rule, not settlement's:
    # a true tie goes to the even digit.
    assert round_measured(0.0000005, 6) == 0.0
    assert round_measured(0.0000015, 6) == 0.000002


def test_a_measured_statistic_keeps_its_sign() -> None:
    # A negative exposure or drawdown must not be pulled toward zero.
    assert round_measured(-0.1234567, 6) == -0.123457


def test_a_large_exponent_is_quantised_rather_than_refused() -> None:
    # Quantising 1e303 to six places produces 310 digits, more than the default
    # 28-digit decimal context, which raises InvalidOperation instead of
    # returning the number.
    assert round_measured(1e303, 6) == 1e303


def test_a_non_finite_statistic_is_passed_through_unrounded() -> None:
    # This helper does not invent a number where there is none, and it does not
    # hide one either: a caller that must not publish an infinity screens it out
    # first. The response assembly is the backstop, and it refuses one at
    # serialisation rather than writing a body no JSON reader can parse.
    assert round_measured(float("inf"), 6) == float("inf")
    assert round_measured(float("nan"), 6) != round_measured(float("nan"), 6)
