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
from collections.abc import Collection
from dataclasses import dataclass
from decimal import Context, Decimal
from typing import Literal

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraint_rules import (
    FACTOR_NAMES,
    TICKER_PATTERN,
    TargetKind,
)
from portfolio_rebalancer.models import (
    ConstraintUnit,
    Diagnostic,
    ExclusionConstraint,
    NumericConstraintType,
    ObjectiveType,
    PipelineFailure,
    StructuredConstraint,
    UserObjective,
)
from portfolio_rebalancer.money import to_decimal

ConstraintType = NumericConstraintType | Literal["EXCLUDE_TICKER"]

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
_COUNT_RE = re.compile(r"(?<![\w.,+\-])(\d+)\s+trades?\b", re.IGNORECASE)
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


def _amount_to_decimal(raw: str) -> Decimal | None:
    """Read one HKD amount, or ``None`` when the digits are not well formed.

    Trailing full stops and clause commas are punctuation, not part of the
    amount, so they are trimmed before the whole number is validated; anything
    that still does not read as one well-formed amount is dropped rather than
    truncated to its leading digits.
    """

    trimmed = raw.rstrip(".,")
    if not _AMOUNT_FULL.fullmatch(trimmed):
        return None
    return Decimal(trimmed.replace(",", ""))


def find_hkd_amounts(text: str) -> tuple[Extracted[Decimal], ...]:
    """Return every ``<hkd>`` form, thousands separators removed, in source order."""

    results: list[Extracted[Decimal]] = []
    for match in _HKD_RE.finditer(text):
        amount = _amount_to_decimal(match.group(1))
        if amount is None:
            continue
        trimmed_length = len(match.group(1).rstrip(".,"))
        span = Span(match.start(), match.start(1) + trimmed_length)
        results.append(Extracted(amount, span))
    return tuple(results)


def find_trade_counts(text: str) -> tuple[Extracted[int], ...]:
    """Return every ``<n> trade[s]`` form in source order.

    The singular is accepted because §3.5 writes the template as
    ``<n> trade[s]``: "1 trade" is the natural wording for a one-trade cap.
    """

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


# ---------------------------------------------------------------------------
# Canonicalisation: ``Agent.md`` §3.5 text -> ordered constraint objects
# ---------------------------------------------------------------------------
#
# Every clause is matched against the template table as a whole (``fullmatch``)
# rather than searched with ``finditer``: a partial match would let one clause
# silently produce a constraint from another clause's numbers. The table is
# ordered from most specific to most general, and a clause that reaches no row is
# rejected instead of being dropped, because a dropped clause would let the
# caller believe a limit was understood when nothing was.

_MAX_BOUND = (
    r"(?:at\s+most|(?:at\s+)?no\s+more\s+than|(?:at\s+)?not\s+more\s+than"
    r"|at\s+or\s+below|below|under|up\s+to|(?:at\s+)?less\s+than)"
)
_MIN_BOUND = (
    r"(?:at\s+least|(?:at\s+)?no\s+less\s+than|(?:at\s+)?not\s+less\s+than"
    r"|at\s+or\s+above|above|(?:at\s+)?more\s+than|minimum\s+of)"
)
_BOUND = rf"(?P<bound>{_MAX_BOUND}|{_MIN_BOUND})"
_MAX_ONLY = rf"(?P<bound>{_MAX_BOUND})"
_MIN_ONLY = rf"(?P<bound>{_MIN_BOUND})"
_MIN_BOUND_FULL = re.compile(_MIN_BOUND, re.IGNORECASE)

_KEEP = r"(?:keep(?:s|ing)?|hold(?:s|ing)?|maintain(?:s|ing)?)"
_CAP = r"(?:cap(?:s|ped)?|limit(?:s|ted)?)"
_VERB = rf"(?:{_KEEP}|{_CAP})"
_TAIL = r"(?:\s+of\s+the\s+portfolio)?"
_PCT_VALUE = rf"(?P<value>\d+(?:\.\d+)?){_PERCENT_TOKEN}"
_NUM_VALUE = r"(?P<value>[+-]?\d+(?:\.\d+)?)"
_HKD_VALUE = rf"(?:HKD|HK\$)\s*(?P<value>{_AMOUNT_RUN})"

# A full stop or comma ends a clause only when whitespace or the end of the text
# follows it: the same characters appear inside decimals (``0.3``), thousands
# separators (``500,000``), and Hong Kong tickers (``0700.HK``).
_CLAUSE_SPLIT = re.compile(
    r";|\.(?=\s|$)|,(?=\s|$)|\b(?:while|and)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedConstraint:
    """One canonical constraint, before it becomes a response object."""

    id: str
    type: ConstraintType
    target: str | None
    value: Decimal | None
    unit: ConstraintUnit | None
    source_text: str


@dataclass(frozen=True)
class ParsedObjective:
    """What the objective text states: at most one objective, and its limits."""

    objective_type: ObjectiveType | None
    constraints: tuple[ParsedConstraint, ...]


def canonical_id_key(identifier: str) -> tuple[int, int, str]:
    """Order constraint IDs canonically: ``C9`` before ``C10``.

    A plain string comparison puts ``C10`` first, which would make reporting order
    depend on how many constraints the caller happened to state. IDs that are not
    ``C`` followed by digits sort after the canonical ones, by their text.
    """

    suffix = identifier[1:]
    return (0, int(suffix), "") if suffix.isdigit() else (1, 0, identifier)


@dataclass(frozen=True)
class _Template:
    """One grammar row: the full-clause pattern and how to read its groups."""

    kind: str
    pattern: re.Pattern[str]


_TEMPLATES: tuple[_Template, ...] = (
    _Template(
        "top5",
        re.compile(
            rf"^(?:{_KEEP}\s+)?top[\s-]?(?:5|five)(?:\s+positions)?\s+"
            rf"{_MAX_ONLY}\s+{_PCT_VALUE}(?:\s+in\s+total)?$",
            re.IGNORECASE,
        ),
    ),
    _Template(
        "active",
        re.compile(
            rf"^(?P<target>.+?)\s+active\s+weight\s+{_MAX_ONLY}\s+{_PCT_VALUE}$",
            re.IGNORECASE,
        ),
    ),
    _Template(
        "factor",
        re.compile(
            rf"^(?P<target>.+?)\s+(?:factor\s+)?exposure\s+{_BOUND}\s+"
            rf"{_NUM_VALUE}$",
            re.IGNORECASE,
        ),
    ),
    _Template(
        "trades",
        re.compile(
            rf"^{_MAX_ONLY}\s+(?P<value>\d+)\s+trade[s]?$",
            re.IGNORECASE,
        ),
    ),
    _Template(
        "cash_tail",
        re.compile(
            rf"^(?:{_KEEP}\s+)?{_BOUND}\s+{_PCT_VALUE}\s+in\s+cash$",
            re.IGNORECASE,
        ),
    ),
    _Template(
        "cash_head",
        re.compile(rf"^cash\s+{_BOUND}\s+{_PCT_VALUE}{_TAIL}$", re.IGNORECASE),
    ),
    _Template(
        "expected_return",
        re.compile(
            rf"^(?:the\s+)?expected\s+return(?:\s+of)?\s+{_MIN_ONLY}\s+"
            rf"{_PCT_VALUE}$",
            re.IGNORECASE,
        ),
    ),
    _Template(
        "volatility",
        re.compile(
            rf"^(?:the\s+)?(?:portfolio\s+)?volatility\s+{_MAX_ONLY}\s+"
            rf"{_PCT_VALUE}$",
            re.IGNORECASE,
        ),
    ),
    _Template(
        "beta",
        re.compile(
            rf"^(?:the\s+)?(?:portfolio\s+)?beta\s+{_BOUND}\s+{_NUM_VALUE}$",
            re.IGNORECASE,
        ),
    ),
    _Template(
        "tracking_error",
        re.compile(
            rf"^(?:the\s+)?tracking\s+error\s+{_MAX_ONLY}\s+{_PCT_VALUE}$",
            re.IGNORECASE,
        ),
    ),
    _Template(
        "turnover",
        re.compile(
            rf"^(?:the\s+)?turnover\s+{_MAX_ONLY}\s+{_PCT_VALUE}$",
            re.IGNORECASE,
        ),
    ),
    _Template(
        "realized_gain",
        re.compile(
            rf"^(?:{_KEEP}\s+)?(?:realized|realised)\s+gains?\s+{_MAX_ONLY}\s+"
            rf"{_HKD_VALUE}$",
            re.IGNORECASE,
        ),
    ),
    _Template(
        "exclude",
        re.compile(
            r"^(?:exclude|do\s+not\s+(?:buy|hold|trade))\s+(?P<target>\S+)$",
            re.IGNORECASE,
        ),
    ),
    _Template(
        "range",
        re.compile(
            rf"^(?:{_KEEP}\s+)?(?P<target>.+?)\s+between\s+"
            rf"(?P<low>\d+(?:\.\d+)?){_PERCENT_TOKEN}\s+and\s+"
            rf"(?P<high>\d+(?:\.\d+)?){_PERCENT_TOKEN}{_TAIL}$",
            re.IGNORECASE,
        ),
    ),
    _Template(
        "bound_target",
        re.compile(
            rf"^(?:{_VERB}\s+)?(?P<target>.+?)\s+{_BOUND}\s+{_PCT_VALUE}{_TAIL}$",
            re.IGNORECASE,
        ),
    ),
)

_OBJECTIVES: tuple[tuple[re.Pattern[str], ObjectiveType], ...] = (
    (
        re.compile(
            r"^minimi[sz]e\s+(?:the\s+)?(?:portfolio\s+)?volatility$",
            re.IGNORECASE,
        ),
        ObjectiveType.MINIMIZE_VOLATILITY,
    ),
    (
        re.compile(
            r"^maximi[sz]e\s+(?:the\s+)?sharpe(?:\s+ratio)?$",
            re.IGNORECASE,
        ),
        ObjectiveType.MAXIMIZE_SHARPE,
    ),
    (
        re.compile(
            r"^minimi[sz]e\s+(?:the\s+)?tracking\s+error$",
            re.IGNORECASE,
        ),
        ObjectiveType.MINIMIZE_TRACKING_ERROR,
    ),
    (
        re.compile(r"^minimi[sz]e\s+(?:the\s+)?turnover$", re.IGNORECASE),
        ObjectiveType.MINIMIZE_TURNOVER,
    ),
)

_TARGET_RETURN = re.compile(
    rf"^target\s+(?:an?\s+)?(?:annual\s+)?return\s+of\s+{_PCT_VALUE}$",
    re.IGNORECASE,
)

# Wording that must be refused before any template runs. A preference is not a
# limit, a vague quantity has no value to read, and a bare "$" does not say which
# currency: in each case the honest answer is a rejection, never an inferred
# number, because a guessed limit is indistinguishable from a stated one in the
# response.
_PREFERENCE_MARKERS = re.compile(
    r"\b(?:prefer(?:ably|red|s)?|ideally|if\s+possible|try(?:ing)?\s+to"
    r"|would\s+like)\b",
    re.IGNORECASE,
)
_VAGUE_MARKERS = re.compile(
    r"\b(?:a\s+little|a\s+bit|somewhat|roughly|about|approximately|around"
    r"|reasonable|more\s+or\s+less)\b",
    re.IGNORECASE,
)
_RISK_WORD = re.compile(r"\brisk(?:y|ier)?\b", re.IGNORECASE)
_VOLATILITY_WORD = re.compile(r"\bvolatility\b", re.IGNORECASE)
_BARE_DOLLAR = re.compile(r"(?<!HK)\$", re.IGNORECASE)


@dataclass(frozen=True)
class _Parsed:
    """One constraint read from a clause, before the ID is assigned."""

    type: ConstraintType
    target: str | None
    value: Decimal | None
    unit: ConstraintUnit | None


def _direction(bound: str) -> str:
    """Return ``MIN`` or ``MAX`` for a matched bound phrase."""

    return "MIN" if _MIN_BOUND_FULL.fullmatch(bound) else "MAX"


def _unsupported(clause: str, detail: str) -> Diagnostic:
    return Diagnostic(
        code=ErrorCode.UNSUPPORTED_PHRASE,
        message=f"user_objective: {detail}: {clause!r}",
        field_path="text",
    )


def _ambiguous(clause: str, detail: str) -> Diagnostic:
    return Diagnostic(
        code=ErrorCode.AMBIGUOUS_PHRASE,
        message=f"user_objective: {detail}: {clause!r}",
        field_path="text",
    )


def _reject_unparsable_wording(clause: str) -> Diagnostic | None:
    """Refuse wording that names no measurable limit, before any guessing.

    The checks are ordered by how specific the diagnosis is: a preference keeps
    its dedicated code even when the same clause also reads vaguely, and "risk"
    is explained as an unnamed quantity rather than as a vague word.
    """

    if _PREFERENCE_MARKERS.search(clause):
        return Diagnostic(
            code=ErrorCode.SOFT_CONSTRAINT_UNSUPPORTED,
            message=(
                "user_objective: the text states a preference rather than a "
                f"hard limit: {clause!r}"
            ),
            field_path="text",
        )
    if _BARE_DOLLAR.search(clause):
        return _ambiguous(
            clause,
            "a bare '$' does not name a currency; write HKD or HK$",
        )
    if _RISK_WORD.search(clause) and not _VOLATILITY_WORD.search(clause):
        return _ambiguous(
            clause,
            "'risk' does not name a measurable quantity; state a limit on "
            "volatility",
        )
    if _VAGUE_MARKERS.search(clause):
        return _ambiguous(clause, "the text states no measurable limit")
    return None


def _resolve_target(
    raw: str,
    sector_names: Collection[str],
    tickers: Collection[str],
    *,
    allow_unknown_ticker: bool,
) -> tuple[str, TargetKind] | str:
    """Resolve a subject to a canonical target, or return why it failed.

    A sector name is matched against what ``market_data`` supplies, not against
    a name shape: every alphabetic word is ticker-shaped once upper-cased, so a
    shape test would make every sector clause ambiguous. A ticker that the
    universe does not contain is only accepted for exclusions, because a weight
    bound on an unpriced asset cannot be evaluated.
    """

    subject = raw.strip()
    lowered = subject.lower()
    if lowered.endswith(" sector"):
        named = subject[: -len(" sector")].strip()
        for name in sector_names:
            if name.lower() == named.lower():
                return name, TargetKind.SECTOR
        return f"sector {named!r} is not supplied by market_data.assets[].sector"

    sector = next(
        (name for name in sector_names if name.lower() == lowered),
        None,
    )
    upper = subject.upper()
    if sector is not None and upper in set(tickers):
        return (
            f"{subject!r} is both a supplied sector and a supplied ticker; "
            "write 'sector' to choose the sector"
        )
    if sector is not None:
        return sector, TargetKind.SECTOR
    if upper in set(tickers):
        return upper, TargetKind.TICKER
    if allow_unknown_ticker and TICKER_PATTERN.fullmatch(upper):
        return upper, TargetKind.TICKER
    return f"{subject!r} is neither a supplied sector nor a universe ticker"


def _factor_target(raw: str) -> str | None:
    name = "_".join(raw.strip().lower().split())
    return name if name in FACTOR_NAMES else None


def _position_or_sector(
    target: str,
    kind: TargetKind,
    direction: str,
    value: Decimal,
) -> _Parsed:
    if kind is TargetKind.TICKER:
        constraint_type: ConstraintType = (
            "MIN_POSITION_WEIGHT" if direction == "MIN" else "MAX_POSITION_WEIGHT"
        )
    else:
        constraint_type = (
            "MIN_SECTOR_WEIGHT" if direction == "MIN" else "MAX_SECTOR_WEIGHT"
        )
    return _Parsed(constraint_type, target, value, ConstraintUnit.DECIMAL)


def _constrained_value(template: _Template, match: re.Match[str]) -> Decimal | None:
    """Read the numeric group according to the template's kind."""

    raw = match["value"]
    if template.kind in {"trades"}:
        return Decimal(int(raw))
    if template.kind == "realized_gain":
        return _amount_to_decimal(raw)
    if template.kind in {"beta", "factor"}:
        return Decimal(raw)
    return _to_fraction(raw)


def _from_match(
    template: _Template,
    match: re.Match[str],
    clause: str,
    sector_names: Collection[str],
    tickers: Collection[str],
) -> tuple[ObjectiveType | None, tuple[_Parsed, ...]] | Diagnostic:
    kind = template.kind

    if kind == "exclude":
        upper = match["target"].strip().upper()
        if not TICKER_PATTERN.fullmatch(upper):
            return _unsupported(clause, "an exclusion must name a ticker")
        return None, (_Parsed("EXCLUDE_TICKER", upper, None, None),)

    if kind == "range":
        resolved = _resolve_target(
            match["target"],
            sector_names,
            tickers,
            allow_unknown_ticker=False,
        )
        if isinstance(resolved, str):
            return _unsupported(clause, resolved)
        target, target_kind = resolved
        low = _to_fraction(match["low"])
        high = _to_fraction(match["high"])
        if low >= high:
            return Diagnostic(
                code=ErrorCode.MALFORMED_RANGE,
                message=(
                    "user_objective: the range must run from a lower to a higher "
                    f"bound, not {low} to {high}: {clause!r}"
                ),
                field_path="text",
            )
        lower = _position_or_sector(target, target_kind, "MIN", low)
        upper = _position_or_sector(target, target_kind, "MAX", high)
        return None, (lower, upper)

    value = _constrained_value(template, match)
    if value is None:
        return _unsupported(clause, "the amount is not a well-formed HKD value")
    bound = match["bound"]
    direction = _direction(bound)

    if kind == "top5":
        return None, (_Parsed("MAX_TOP5_WEIGHT", None, value, ConstraintUnit.DECIMAL),)
    if kind == "trades":
        return None, (_Parsed("MAX_TRADES", None, value, ConstraintUnit.COUNT),)
    if kind == "realized_gain":
        return None, (
            _Parsed("MAX_REALIZED_GAIN_HKD", None, value, ConstraintUnit.HKD),
        )
    if kind == "volatility":
        return None, (_Parsed("MAX_VOLATILITY", None, value, ConstraintUnit.DECIMAL),)
    if kind == "tracking_error":
        return None, (
            _Parsed("MAX_TRACKING_ERROR", None, value, ConstraintUnit.DECIMAL),
        )
    if kind == "turnover":
        return None, (_Parsed("MAX_TURNOVER", None, value, ConstraintUnit.DECIMAL),)
    if kind == "expected_return":
        return None, (
            _Parsed("MIN_EXPECTED_RETURN", None, value, ConstraintUnit.DECIMAL),
        )
    if kind == "cash_head" or kind == "cash_tail":
        constraint_type: ConstraintType = (
            "MIN_CASH_WEIGHT" if direction == "MIN" else "MAX_CASH_WEIGHT"
        )
        return None, (_Parsed(constraint_type, None, value, ConstraintUnit.DECIMAL),)
    if kind == "beta":
        constraint_type = "MIN_BETA" if direction == "MIN" else "MAX_BETA"
        return None, (_Parsed(constraint_type, None, value, ConstraintUnit.DECIMAL),)
    if kind == "active":
        resolved = _resolve_target(
            match["target"],
            sector_names,
            tickers,
            allow_unknown_ticker=False,
        )
        if isinstance(resolved, str):
            return _unsupported(clause, resolved)
        target, target_kind = resolved
        if target_kind is not TargetKind.SECTOR:
            return _unsupported(clause, "an active-weight limit must name a sector")
        return None, (
            _Parsed(
                "MAX_SECTOR_ACTIVE_WEIGHT",
                target,
                value,
                ConstraintUnit.DECIMAL,
            ),
        )
    if kind == "factor":
        factor = _factor_target(match["target"])
        if factor is None:
            return _unsupported(
                clause,
                "the exposure target must be one of the six factors",
            )
        constraint_type = (
            "MIN_FACTOR_EXPOSURE" if direction == "MIN" else "MAX_FACTOR_EXPOSURE"
        )
        return None, (_Parsed(constraint_type, factor, value, ConstraintUnit.DECIMAL),)

    resolved = _resolve_target(
        match["target"],
        sector_names,
        tickers,
        allow_unknown_ticker=False,
    )
    if isinstance(resolved, str):
        return _unsupported(clause, resolved)
    target, target_kind = resolved
    parsed = _position_or_sector(target, target_kind, direction, value)
    if isinstance(parsed, Diagnostic):
        return parsed
    return None, (parsed,)


def _parse_clause(
    clause: str,
    sector_names: Collection[str],
    tickers: Collection[str],
) -> tuple[ObjectiveType | None, tuple[_Parsed, ...]] | Diagnostic:
    """Return the objective or constraints a single clause states."""

    wording = _reject_unparsable_wording(clause)
    if wording is not None:
        return wording

    for template in _TEMPLATES:
        match = template.pattern.fullmatch(clause)
        if match is not None:
            return _from_match(template, match, clause, sector_names, tickers)

    for pattern, objective in _OBJECTIVES:
        if pattern.fullmatch(clause) is not None:
            return objective, ()

    target_return = _TARGET_RETURN.fullmatch(clause)
    if target_return is not None:
        value = _to_fraction(target_return["value"])
        return ObjectiveType.TARGET_RETURN, (
            _Parsed("MIN_EXPECTED_RETURN", None, value, ConstraintUnit.DECIMAL),
        )

    return _unsupported(clause, "no supported phrase matches this clause")


def _mask_ranges(text: str) -> tuple[str, tuple[str, ...]]:
    """Hide each range phrase so its internal ``and`` is never a separator."""

    ranges: list[str] = []
    masked = text
    for match in _RANGE_RE.finditer(text):
        token = f"\x00{len(ranges)}\x00"
        ranges.append(match.group(0))
        masked = masked.replace(match.group(0), token, 1)
    return masked, tuple(ranges)


def _clauses(text: str) -> tuple[str, ...]:
    """Split the objective text into clause strings, ranges kept intact."""

    masked, ranges = _mask_ranges(text)
    clauses: list[str] = []
    for part in _CLAUSE_SPLIT.split(masked):
        restored = part
        for index, original in enumerate(ranges):
            restored = restored.replace(f"\x00{index}\x00", original)
        cleaned = restored.strip().strip(".;,").strip()
        if cleaned.lower().startswith("also "):
            cleaned = cleaned[len("also ") :].strip()
        if cleaned:
            clauses.append(cleaned)
    return tuple(clauses)


def parse_objective_text(
    text: str,
    *,
    sector_names: Collection[str],
    tickers: Collection[str],
) -> ParsedObjective | PipelineFailure:
    """Translate objective text into canonical constraints with stable IDs.

    IDs follow source order (``C1``...), so the same text always produces the
    same identifiers and a response can cite them. A clause the grammar does not
    cover fails the whole document: silently ignoring it would let a limit the
    user believes is applied disappear from the proposal.
    """

    objective: ObjectiveType | None = None
    constraints: list[ParsedConstraint] = []

    for clause in _clauses(text):
        parsed = _parse_clause(clause, sector_names, tickers)
        if isinstance(parsed, Diagnostic):
            return PipelineFailure(status="INPUT_ERROR", diagnostics=(parsed,))

        clause_objective, clause_constraints = parsed
        if clause_objective is not None:
            if objective is not None and objective is not clause_objective:
                return PipelineFailure(
                    status="INPUT_ERROR",
                    diagnostics=(
                        Diagnostic(
                            code=ErrorCode.AMBIGUOUS_PHRASE,
                            message=(
                                "user_objective: the text states two different "
                                f"objectives ({objective} and {clause_objective})"
                            ),
                            field_path="text",
                        ),
                    ),
                )
            objective = clause_objective
        for item in clause_constraints:
            constraints.append(
                ParsedConstraint(
                    id=f"C{len(constraints) + 1}",
                    type=item.type,
                    target=item.target,
                    value=item.value,
                    unit=item.unit,
                    source_text=clause,
                )
            )

    if objective is None and not constraints:
        return PipelineFailure(
            status="INPUT_ERROR",
            diagnostics=(
                Diagnostic(
                    code=ErrorCode.UNSUPPORTED_PHRASE,
                    message=(
                        "user_objective: the text states neither a supported "
                        "objective nor a supported constraint"
                    ),
                    field_path="text",
                ),
            ),
        )

    return ParsedObjective(
        objective_type=objective,
        constraints=tuple(constraints),
    )


# ---------------------------------------------------------------------------
# Text <-> structured agreement (``Agent.md`` §3.3/§3.5)
# ---------------------------------------------------------------------------

# A constraint is compared on its canonical form only; ``id`` and ``source_text``
# are bookkeeping, not statements, so they are deliberately excluded.
CanonicalForm = tuple[str, str | None, Decimal | None, str | None]


def _text_form(item: ParsedConstraint) -> CanonicalForm:
    return (
        item.type,
        item.target,
        item.value,
        None if item.unit is None else item.unit.value,
    )


def _structured_form(item: StructuredConstraint) -> CanonicalForm:
    if isinstance(item, ExclusionConstraint):
        return ("EXCLUDE_TICKER", item.target, None, None)
    return (item.type, item.target, to_decimal(item.value), item.unit.value)


def _describe(form: CanonicalForm) -> str:
    constraint_type, target, value, unit = form
    parts = [constraint_type]
    for part in (target, value, unit):
        if part is not None:
            parts.append(str(part))
    return " ".join(parts)


def check_text_agreement(
    parsed: ParsedObjective,
    objective: UserObjective,
) -> PipelineFailure | None:
    """Reject a document whose text and structured constraints disagree.

    Comparison runs only when both channels state something: a caller who sends
    structured constraints with prose that states no limit has not contradicted
    itself, and the same holds for prose alone. When both are present the two
    sets must match exactly, because a structured value that quietly overrides
    the prose would let the client read one limit and receive another.
    """

    problems: list[Diagnostic] = []

    structured = objective.structured_constraints or []
    stated_objective = objective.objective_type
    if (
        parsed.objective_type is not None
        and stated_objective is not None
        and parsed.objective_type is not stated_objective
    ):
        problems.append(
            Diagnostic(
                code=ErrorCode.CONSTRAINT_TEXT_MISMATCH,
                message=(
                    "user_objective: the text states objective "
                    f"{parsed.objective_type} but objective_type is "
                    f"{stated_objective}"
                ),
                field_path="objective_type",
            )
        )

    if parsed.constraints and structured:
        text_forms = {_text_form(entry) for entry in parsed.constraints}
        structured_forms = {_structured_form(entry) for entry in structured}

        for index, structured_entry in enumerate(structured):
            form = _structured_form(structured_entry)
            if form not in text_forms:
                problems.append(
                    Diagnostic(
                        code=ErrorCode.CONSTRAINT_TEXT_MISMATCH,
                        message=(
                            f"user_objective: structured_constraints[{index}] "
                            f"({_describe(form)}) is not stated in the text"
                        ),
                        field_path=f"structured_constraints[{index}]",
                    )
                )

        reported: set[str] = set()
        for text_entry in parsed.constraints:
            if _text_form(text_entry) in structured_forms or text_entry.id in reported:
                continue
            reported.add(text_entry.id)
            problems.append(
                Diagnostic(
                    code=ErrorCode.CONSTRAINT_TEXT_MISMATCH,
                    message=(
                        f"user_objective: text constraint {text_entry.id} "
                        f"({_describe(_text_form(text_entry))}) is not stated in "
                        "structured_constraints"
                    ),
                    field_path="text",
                )
            )

    if not problems:
        return None
    return PipelineFailure(status="INPUT_ERROR", diagnostics=tuple(problems))
