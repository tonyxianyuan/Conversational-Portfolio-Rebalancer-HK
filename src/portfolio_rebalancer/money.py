"""Money and weight primitives for the JSON-to-``Decimal`` boundary.

JSON numbers arrive as binary doubles, so precision is already lost the moment a
document is parsed. ``to_decimal`` is therefore the single conversion point: it
reads the shortest decimal rendering of the incoming number and returns a
``Decimal``. From there on, every money and weight computation stays in
``Decimal``; re-entering binary arithmetic for amounts or weights is a defect,
not a style choice.

Three quantities, three rules, all stated here so no caller has to guess:

===========  ===============  =============================================
Quantity     Rounding         Why
===========  ===============  =============================================
Money        half-up          Hong Kong settlement convention; ties round
                              away from zero, so a loss mirrors a gain.
Weights      half-even        A tie is a true tie, so the rule must not push
                              the portfolio toward one side; the §5.1 budget
                              identity is verified with a tolerance, so the
                              direction of a tie cannot change compliance.
Metrics      half-even        Derived statistics keep the statistician's
                              convention; ``round_measured`` below, so a
                              decision made on a number and the number
                              published for it cannot round differently.
===========  ===============  =============================================

Rounding is explicit here rather than implicit at output, so callers cannot
"round later" and silently accumulate a different result.
"""

from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal, getcontext, localcontext


def to_decimal(value: float | int | str) -> Decimal:
    """Return the decimal value of a JSON number without binary drift.

    The conversion goes through the string form on purpose: ``Decimal(0.1)``
    yields ``0.1000000000000000055511151231257827``, while
    ``Decimal(str(0.1))`` yields ``0.1``, which is what the document meant.
    Integers and pre-formatted strings take the same path harmlessly.
    """

    return Decimal(str(value))


def _quantize(
    value: Decimal,
    decimals: int,
    field: str,
    rounding: str,
) -> Decimal:
    if decimals < 0:
        raise ValueError(f"{field} decimals must be non-negative")
    if not value.is_finite():
        # quantize would hand the caller a NaN or an infinity either way, and
        # reading the exponent of a non-finite value is not meaningful. The
        # callers that must not publish one screen for it themselves.
        return value
    exponent = int(value.as_tuple().exponent)
    # A value with a large positive exponent needs more digits than the default
    # 28-digit context has: quantising 1e303 to six places produces 310 digits,
    # and the default context raises InvalidOperation rather than returning it.
    # The width below is the result's own digit count, so the operation is as
    # exact as the value allows and only ever widens.
    width = len(value.as_tuple().digits) + max(0, exponent + decimals) + 2
    target = Decimal(1).scaleb(-decimals)
    with localcontext() as context:
        context.prec = max(getcontext().prec, width)
        return value.quantize(target, rounding=rounding)


def round_money(amount: Decimal, decimals: int) -> Decimal:
    """Round an HKD amount half-up to ``decimals`` places.

    Half-up matches Hong Kong settlement rounding and the currency rule in
    ``Agent.md`` §5, and it rounds away from zero, so a negative amount (a
    realised loss) is treated symmetrically with a positive one.
    """

    return _quantize(amount, decimals, "money", ROUND_HALF_UP)


def round_weight(weight: Decimal, decimals: int) -> Decimal:
    """Round a portfolio weight half-even to ``decimals`` places.

    Weights are computed, not settled: at an exact tie half-even keeps the
    rounded portfolio from being biased upward, and because the §5.1 budget
    identity is checked against a tolerance, a half-step in either direction
    can never change a compliance verdict.
    """

    return _quantize(weight, decimals, "weight", ROUND_HALF_EVEN)


def round_measured(value: float, decimals: int) -> float:
    """Round a computed statistic half-even to ``decimals`` places.

    A statistic such as a volatility or a liquidity ratio arrives as a binary
    float, so it goes through its shortest decimal form first: a 0.062 that
    evaluates to 0.062000000000000006 is the same number, and quantising the
    raw float would turn representation noise into a published digit.

    This is the only place that rule is written down. A caller that decides
    something *about* a published number - a threshold test against a
    liquidity ratio, say - calls this first and tests the value it will
    actually publish, so the digit a reader sees and the verdict beside it
    cannot disagree.
    """

    return float(_quantize(to_decimal(value), decimals, "metric", ROUND_HALF_EVEN))
