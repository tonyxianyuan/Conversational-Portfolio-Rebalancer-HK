"""Money and weight primitives for the JSON-to-``Decimal`` boundary.

JSON numbers arrive as binary doubles, so precision is already lost the moment a
document is parsed. ``to_decimal`` is therefore the single conversion point: it
reads the shortest decimal rendering of the incoming number and returns a
``Decimal``. From there on, every money and weight computation stays in
``Decimal``; re-entering binary arithmetic for amounts or weights is a defect,
not a style choice.

Rounding is explicit here rather than implicit at output, so callers cannot
"round later" and silently accumulate a different result.
"""

from decimal import ROUND_HALF_UP, Decimal


def to_decimal(value: float | int | str) -> Decimal:
    """Return the decimal value of a JSON number without binary drift.

    The conversion goes through the string form on purpose: ``Decimal(0.1)``
    yields ``0.1000000000000000055511151231257827``, while
    ``Decimal(str(0.1))`` yields ``0.1``, which is what the document meant.
    Integers and pre-formatted strings take the same path harmlessly.
    """

    return Decimal(str(value))


def _quantize(value: Decimal, decimals: int, field: str) -> Decimal:
    if decimals < 0:
        raise ValueError(f"{field} decimals must be non-negative")
    return value.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)


def round_money(amount: Decimal, decimals: int) -> Decimal:
    """Round an HKD amount half-up to ``decimals`` places.

    Half-up matches Hong Kong settlement rounding and the contract in
    ``Agent.md`` §5, and it rounds away from zero, so a negative amount (a
    realised loss) is treated symmetrically with a positive one.
    """

    return _quantize(amount, decimals, "money")


def round_weight(weight: Decimal, decimals: int) -> Decimal:
    """Round a portfolio weight half-up to ``decimals`` places.

    Weights use the same rule as amounts: they are serialized evidence, not
    derived statistics, so they follow the caller-facing half-up convention
    rather than the half-even rule reserved for computed metrics.
    """

    return _quantize(weight, decimals, "weight")
