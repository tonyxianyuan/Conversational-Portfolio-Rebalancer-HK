"""Numeric extraction for the objective grammar in ``Agent.md`` §3.5.

This is the first parsing stage and it stops deliberately early: it turns a
recognised *numeric form* into an exact ``Decimal`` together with the source span
it was read from, and decides nothing else. Which constraint a number belongs to
is settled later; a form the grammar does not list is simply not extracted, so
the clause that carried it fails to match downstream instead of being guessed
here.

Percentages become exact decimal fractions (``45%`` → ``Decimal("0.45")``) so a
parsed constraint can be compared with a structured one without a tolerance, and
that conversion runs in a context sized to the literal's own digits. The default
28-digit context would silently round a longer literal, which would make the
agreement check depend on how the caller happened to write the number.

Every pattern carries a lookbehind that refuses to start inside a word, a
decimal, or after a sign, so ``-5%`` is *not* read as ``5%``: the malformed form
yields nothing and the clause is rejected later. A parsing layer that quietly
drops a sign is worse than one that returns no match at all.
"""

import re
from dataclasses import dataclass
from decimal import Context, Decimal

_NUMBER = r"\d+(?:\.\d+)?"
# A malformed grouping such as "5,00,000" must not be read as its prefix "5",
# so the amount is captured loosely and then validated as a whole.
_AMOUNT_RUN = r"[\d.,]+"
_AMOUNT_FULL = re.compile(r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
# "Immediately followed" per §3.5: the sign hugs the number, whereas the word
# "percent" is a separate token and therefore needs a separator.
_PERCENT_TOKEN = r"(?:%|\s+percent\b)"

_PERCENT_RE = re.compile(
    rf"(?<![\w.,+\-])({_NUMBER}){_PERCENT_TOKEN}",
    re.IGNORECASE,
)
_HKD_RE = re.compile(rf"(?<!\w)(?:HKD|HK\$)\s*({_AMOUNT_RUN})", re.IGNORECASE)
_COUNT_RE = re.compile(r"(?<![\w.,+\-])(\d+)\s+trades\b", re.IGNORECASE)
_RANGE_RE = re.compile(
    rf"(?<!\w)between\s+({_NUMBER}){_PERCENT_TOKEN}\s+and\s+"
    rf"({_NUMBER}){_PERCENT_TOKEN}",
    re.IGNORECASE,
)
_PLAIN_RE = re.compile(rf"(?<![\w.,])([+-]?{_NUMBER})")


@dataclass(frozen=True)
class Span:
    """A half-open ``[start, end)`` slice of the text the value came from."""

    start: int
    end: int

    def text(self, source: str) -> str:
        """Return the exact substring, which ``source_text`` must quote."""
        return source[self.start : self.end]


@dataclass(frozen=True)
class Extracted[ValueT]:
    """A value and the source span it was read from."""

    value: ValueT
    span: Span


@dataclass(frozen=True)
class PercentageRange:
    """Both ends of a ``between <pct> and <pct>`` phrase, in source order."""

    low: Decimal
    high: Decimal


def _to_fraction(literal: str) -> Decimal:
    """Return a percentage literal as an exact decimal fraction."""

    value = Decimal(literal)
    digits = max(len(value.as_tuple().digits), 1)
    return value.scaleb(-2, context=Context(prec=digits))


def find_percentages(text: str) -> tuple[Extracted[Decimal], ...]:
    """Return every ``<pct>`` form in source order as a decimal fraction."""

    return tuple(
        Extracted(_to_fraction(match.group(1)), Span(match.start(), match.end()))
        for match in _PERCENT_RE.finditer(text)
    )


def find_hkd_amounts(text: str) -> tuple[Extracted[Decimal], ...]:
    """Return every ``<hkd>`` form, thousands separators removed, in source order.

    Trailing full stops and clause commas are punctuation, not part of the
    amount, so they are trimmed before the whole number is validated; anything
    that still does not read as one well-formed amount is dropped rather than
    truncated to its leading digits.
    """

    results: list[Extracted[Decimal]] = []
    for match in _HKD_RE.finditer(text):
        raw = match.group(1).rstrip(".,")
        if not _AMOUNT_FULL.fullmatch(raw):
            continue
        span = Span(match.start(), match.start(1) + len(raw))
        results.append(Extracted(Decimal(raw.replace(",", "")), span))
    return tuple(results)


def find_trade_counts(text: str) -> tuple[Extracted[int], ...]:
    """Return every ``<n> trades`` form in source order."""

    return tuple(
        Extracted(int(match.group(1)), Span(match.start(), match.end()))
        for match in _COUNT_RE.finditer(text)
    )


def find_percentage_ranges(text: str) -> tuple[Extracted[PercentageRange], ...]:
    """Return every ``between <pct> and <pct>`` phrase in source order.

    The ends are returned in source order without judging them: ``between 20%
    and 10%`` extracts ``low=0.20, high=0.10`` so the caller can reject the
    malformed range with a precise diagnostic rather than claim nothing matched.
    """

    return tuple(
        Extracted(
            PercentageRange(_to_fraction(match.group(1)), _to_fraction(match.group(2))),
            Span(match.start(), match.end()),
        )
        for match in _RANGE_RE.finditer(text)
    )


def find_plain_numbers(text: str) -> tuple[Extracted[Decimal], ...]:
    """Return signed unitless numbers, excluding every other numeric form.

    Beta and factor-exposure templates take ``<num>``, so a bare number must not
    be claimed twice: those inside a percentage, an HKD amount, or a trade count
    are dropped, leaving only the numbers the grammar leaves unmarked.
    """

    blocked = [
        match.span()
        for pattern in (_PERCENT_RE, _HKD_RE, _COUNT_RE)
        for match in pattern.finditer(text)
    ]
    results: list[Extracted[Decimal]] = []
    for match in _PLAIN_RE.finditer(text):
        start, end = match.start(), match.end()
        overlaps = any(
            start < blocked_end and blocked_start < end
            for blocked_start, blocked_end in blocked
        )
        if overlaps:
            continue
        results.append(Extracted(Decimal(match.group(1)), Span(start, end)))
    return tuple(results)
