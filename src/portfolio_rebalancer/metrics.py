"""Pre/post metrics: what each book is expected to earn and how far it can move.

Decisions this module owns, fixed here so later stages do not re-litigate them:

==============================  =============================================
Question                        Rule
==============================  =============================================
What "post" means               the rounded book, from its share counts and
                                final cash, never the continuous target: a
                                proposal is judged on the book the client would
                                actually hold (``Architecture.md`` §6.4).
Cash                            a weight with zero return and zero variance. It
                                dilutes every per-unit figure — expected return,
                                beta, factor scores — because a client holding
                                20% cash does not hold the expected return of a
                                fully invested portfolio.
Missing input                   ``None`` plus a diagnostic explaining the
                                condition, and a ``method`` that says what is
                                unavailable. Zero is a number and is never the
                                stand-in for a missing one.
Zero denominator                ``None``: a Sharpe ratio over zero volatility is
                                undefined, not infinite and not zero.
Annualisation                   the configured factor, with no implicit 252: the
                                contract makes the factor mandatory because a
                                daily figure multiplied by a guessed constant is
                                a fabricated number (``Agent.md`` §5).
Tolerance                       not used here. A tolerance bounds a
                                comparison; applying one to holdings would
                                drop a real position and let a metric report
                                itself complete over a book it only partly
                                read, so every weight above zero counts.
==============================  =============================================

Every function here is pure: it reads the two books and the supplied inputs and
returns numbers plus reasons. Nothing raises for absent data and nothing decides
a response status.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.models import Diagnostic, distinct_diagnostics
from portfolio_rebalancer.normalization import NormalizedPortfolio, NormalizedState
from portfolio_rebalancer.validation import ValidatedInputs

if TYPE_CHECKING:
    from portfolio_rebalancer.verification import PostTradeState

DECIMAL = "DECIMAL"
RATIO = "RATIO"

FACTOR_NAMES: tuple[str, ...] = (
    "growth",
    "value",
    "momentum",
    "quality",
    "low_volatility",
    "size",
)

_TOP_HOLDINGS = 5
_BENCHMARK_ABSENT = (
    "portfolio_state: no benchmark weights were supplied, so no benchmark "
    "comparison is available"
)


@dataclass(frozen=True)
class Book:
    """One book's weights: the assets in universe order plus the cash leg."""

    tickers: tuple[str, ...]
    asset_weights: tuple[float, ...]
    cash_weight: float


@dataclass(frozen=True)
class MetricInputs:
    """Everything a metric may read, aligned to the universe once.

    ``covariance`` is ``None`` when the supplied volatilities were incomplete
    and no matrix was built, and ``benchmark`` is ``None`` when the request
    carries no benchmark; both absences are recorded inputs, not defects of this
    module, so the reason travels with the number rather than being guessed.
    """

    tickers: tuple[str, ...]
    expected_returns: tuple[float | None, ...]
    betas: tuple[float, ...]
    covariance: NDArray[np.float64] | None
    benchmark: tuple[float, ...] | None
    risk_free_rate_annual: float
    sectors: tuple[str, ...] = ()
    factor_scores: Mapping[str, tuple[float | None, ...]] = field(
        default_factory=dict
    )
    series: tuple[tuple[float | None, ...], ...] | None = None
    sortino_mar_annual: float = 0.0
    annualization_factor: int = 1


@dataclass(frozen=True)
class Measurement:
    """One computed number, or the reason there is none."""

    value: float | None
    reason: Diagnostic | None = None


@dataclass(frozen=True)
class MetricComparison:
    """A metric as the response publishes it: pre, post, delta, unit, method."""

    pre: float | None
    post: float | None
    delta: float | None
    unit: str
    method: str


@dataclass(frozen=True)
class MetricsReport:
    """Every metric in publication order, plus the reasons for any null."""

    values: Mapping[str, MetricComparison]
    diagnostics: tuple[Diagnostic, ...]

    def value(self, name: str) -> MetricComparison:
        return self.values[name]


def _unavailable(code: ErrorCode, message: str, field_path: str) -> Measurement:
    return Measurement(
        value=None,
        reason=Diagnostic(code=code, message=message, field_path=field_path),
    )


def pre_trade_book(portfolio: NormalizedPortfolio) -> Book:
    """Return today's book from the normalized portfolio, in universe order."""

    weights = {
        position.ticker: float(position.weight) for position in portfolio.positions
    }
    return Book(
        tickers=portfolio.universe.tickers,
        asset_weights=tuple(
            weights.get(ticker, 0.0) for ticker in portfolio.universe.tickers
        ),
        cash_weight=float(portfolio.cash_weight),
    )


def post_trade_book(state: PostTradeState) -> Book:
    """Return the rounded book, from its own weights rather than the target."""

    return Book(
        tickers=tuple(state.tickers),
        asset_weights=tuple(float(state.weight(ticker)) for ticker in state.tickers),
        cash_weight=float(state.cash_weight),
    )


def build_inputs(state: NormalizedState, validated: ValidatedInputs) -> MetricInputs:
    """Collect the metric inputs once, aligned to the universe."""

    tickers = state.portfolio.universe.tickers
    assets = {asset.ticker: asset for asset in validated.market_data.assets}
    config = validated.calculation_config
    covariance = state.covariance
    return MetricInputs(
        tickers=tickers,
        expected_returns=tuple(
            assets[ticker].expected_return_annual for ticker in tickers
        ),
        betas=tuple(float(assets[ticker].require_beta()) for ticker in tickers),
        covariance=None if covariance is None else covariance.values,
        benchmark=None
        if state.portfolio.universe.benchmark_weights is None
        else tuple(
            float(state.portfolio.universe.benchmark_weights.get(ticker, 0.0))
            for ticker in tickers
        ),
        risk_free_rate_annual=config.risk_free_rate_annual,
        sectors=tuple(
            state.portfolio.universe.sector_by_ticker[ticker] for ticker in tickers
        ),
        factor_scores={
            name: tuple(
                None
                if assets[ticker].factor_exposures is None
                else getattr(assets[ticker].factor_exposures, name)
                for ticker in tickers
            )
            for name in FACTOR_NAMES
        },
        series=_aligned_series(validated, tickers),
        sortino_mar_annual=config.sortino_mar_annual,
        annualization_factor=config.annualization_factor,
    )


def _aligned_series(
    validated: ValidatedInputs,
    tickers: Sequence[str],
) -> tuple[tuple[float | None, ...], ...] | None:
    """Return the supplied series with one column per universe ticker.

    A row that omits a ticker becomes ``None`` in that column rather than a
    dropped row or an implicit zero: a missing observation is not a flat day, and
    a shorter row would silently give the portfolio a different weight vector.
    """

    series = validated.market_data.return_series
    if series is None:
        return None
    return tuple(
        tuple(row.returns.get(ticker) for ticker in tickers) for row in series.rows
    )


def _held(book: Book) -> list[tuple[int, float]]:
    """Return ``(index, weight)`` for every asset the book actually holds.

    There is no materiality filter, and none may be added. Dropping a small
    holding would let a metric report itself complete while a real position's
    data was missing, and it would also disagree with the compliance checks,
    which count holdings by their rounded share counts and know nothing about
    a tolerance. A position of one share is a holding.
    """

    return [
        (index, weight)
        for index, weight in enumerate(book.asset_weights)
        if weight > 0.0
    ]


def _expected_return(book: Book, inputs: MetricInputs) -> Measurement:
    """Weighted sum of the supplied annual expected returns; cash earns nothing."""

    held = _held(book)
    if any(inputs.expected_returns[index] is None for index, _ in held):
        return _unavailable(
            ErrorCode.MISSING_EXPECTED_RETURN,
            "market_data.assets: expected_return_annual is missing for a held "
            "asset, so the weighted expected return is unavailable",
            "assets",
        )
    total = 0.0
    for index, weight in held:
        supplied = inputs.expected_returns[index]
        assert supplied is not None
        total += weight * supplied
    return Measurement(total)


_NEGATIVE_VARIANCE_TOLERANCE = 1e-12
"""Variance below this is float round-off from a PSD matrix, not a defect.

Variances here are of order 0.01 to 0.25, so an absolute bound separates the
two cases without a relative scale to get wrong.
"""


def _standard_deviation(
    variance: float,
    *,
    what: str,
    field_path: str,
) -> Measurement:
    """Turn a variance into a deviation, or say why there is not one.

    A materially negative variance means the resolved correlations contradict
    the book — every PSD matrix gives a nonnegative quadratic form — so the
    honest answer is that the risk figure is unavailable, not that risk is zero.
    """

    if not math.isfinite(variance):
        return _unavailable(
            ErrorCode.METRIC_NOT_FINITE,
            f"{what} is not a finite number, so it cannot be reported",
            field_path,
        )
    if variance < -_NEGATIVE_VARIANCE_TOLERANCE:
        return _unavailable(
            ErrorCode.MATRIX_NOT_PSD,
            "market_data correlation inputs: the correlations in use give "
            f"a negative {what} for this book, so it is unavailable",
            field_path,
        )
    return Measurement(0.0 if variance <= 0.0 else math.sqrt(variance))


def _volatility(book: Book, inputs: MetricInputs) -> Measurement:
    """``sqrt(w' * covariance * w)``, already annual by construction."""

    if inputs.covariance is None:
        return _unavailable(
            ErrorCode.MISSING_VOLATILITY,
            "market_data.assets: annual volatility is missing for at least one "
            "universe asset, so no covariance matrix was built",
            "assets",
        )
    weights = np.asarray(book.asset_weights, dtype=np.float64)
    return _standard_deviation(
        float(weights @ inputs.covariance @ weights),
        what="weighted variance",
        field_path="assets",
    )


def _sharpe_ratio(book: Book, inputs: MetricInputs) -> Measurement:
    """Excess return per unit of volatility, both annual."""

    expected = _expected_return(book, inputs)
    if expected.value is None:
        return expected
    volatility = _volatility(book, inputs)
    if volatility.value is None:
        return volatility
    if volatility.value == 0.0:
        return _unavailable(
            ErrorCode.ZERO_DENOMINATOR,
            "the portfolio volatility is zero, so the Sharpe ratio has no "
            "denominator",
            "assets",
        )
    return Measurement(
        (expected.value - inputs.risk_free_rate_annual) / volatility.value
    )


def _beta(book: Book, inputs: MetricInputs) -> Measurement:
    """Weighted sum of the asset betas (supplied or derived); cash has zero beta."""

    return Measurement(
        sum(
            weight * inputs.betas[index]
            for index, weight in _held(book)
        )
    )


def _tracking_error(book: Book, inputs: MetricInputs) -> Measurement:
    """``sqrt(active' * covariance * active)`` against the benchmark weights."""

    if inputs.covariance is None:
        return _unavailable(
            ErrorCode.MISSING_VOLATILITY,
            "market_data.assets: annual volatility is missing for at least one "
            "universe asset, so no covariance matrix was built",
            "assets",
        )
    if inputs.benchmark is None:
        return _unavailable(
            ErrorCode.MISSING_BENCHMARK,
            _BENCHMARK_ABSENT,
            "benchmark",
        )
    active = np.asarray(book.asset_weights, dtype=np.float64) - np.asarray(
        inputs.benchmark, dtype=np.float64
    )
    return _standard_deviation(
        float(active @ inputs.covariance @ active),
        what="active variance",
        field_path="benchmark",
    )


_RETURN_SERIES_ABSENT = (
    "market_data.return_series: the series is absent or does not cover every "
    "held asset for at least two observations"
)


def _period_returns(book: Book, inputs: MetricInputs) -> tuple[float, ...] | None:
    """The book's own return in each aligned period, at today's weights.

    A period that omits a held asset is not aligned and is dropped whole: filling
    the gap with zero would invent a flat day and quietly change the weights of
    every other name in that period.
    """

    if inputs.series is None:
        return None
    held = _held(book)
    aligned: list[float] = []
    for row in inputs.series:
        total = 0.0
        for index, weight in held:
            value = row[index]
            if value is None:
                break
            total += weight * value
        else:
            aligned.append(total)
    return tuple(aligned) if len(aligned) >= 2 else None


def _sortino_ratio(book: Book, inputs: MetricInputs) -> Measurement:
    """Excess over the minimum acceptable return, per unit of downside deviation."""

    expected = _expected_return(book, inputs)
    if expected.value is None:
        return expected
    periods = _period_returns(book, inputs)
    if periods is None:
        return _unavailable(
            ErrorCode.MISSING_RETURN_SERIES, _RETURN_SERIES_ABSENT, "return_series"
        )
    mar_period = inputs.sortino_mar_annual / inputs.annualization_factor
    squares = [
        min(period - mar_period, 0.0) ** 2 for period in periods
    ]
    downside = math.sqrt(sum(squares) / len(squares)) * math.sqrt(
        inputs.annualization_factor
    )
    if not math.isfinite(downside):
        return _unavailable(
            ErrorCode.METRIC_NOT_FINITE,
            "the downside deviation is not a finite number, so the Sortino "
            "ratio cannot be reported",
            "return_series",
        )
    if downside == 0.0:
        return _unavailable(
            ErrorCode.ZERO_DENOMINATOR,
            "every observed period met the minimum acceptable return, so "
            "downside deviation is zero and the Sortino ratio has no "
            "denominator",
            "return_series",
        )
    return Measurement((expected.value - inputs.sortino_mar_annual) / downside)


def _max_drawdown(book: Book, inputs: MetricInputs) -> Measurement:
    """Largest peak-to-trough decline of the fixed-weight equity curve."""

    periods = _period_returns(book, inputs)
    if periods is None:
        return _unavailable(
            ErrorCode.MISSING_RETURN_SERIES, _RETURN_SERIES_ABSENT, "return_series"
        )
    equity, peak, worst = 1.0, 1.0, 0.0
    for period in periods:
        equity *= 1.0 + period
        if not math.isfinite(equity):
            return _unavailable(
                ErrorCode.METRIC_NOT_FINITE,
                "the compounded equity curve is not a finite number, so the "
                "drawdown estimate cannot be reported",
                "return_series",
            )
        peak = max(peak, equity)
        worst = max(worst, (peak - equity) / peak)
    return Measurement(worst)


def _concentration(book: Book, inputs: MetricInputs) -> Measurement:
    """Sum the five largest holding weights, counting every positive weight.

    ``inputs`` is part of the metric signature and is deliberately unused here.
    A tolerance is a bound for comparing two numbers, and using one as a
    materiality threshold would drop a real position: with six holdings of
    0.40, 0.30, 0.20, 0.05, 0.03 and 0.02 and a 0.1 threshold, only three would
    survive and this would report 0.90 while the ``MAX_TOP5_WEIGHT`` check,
    which filters nothing, graded the same book at 0.98.
    """

    held = sorted((weight for _, weight in _held(book)), reverse=True)
    return Measurement(sum(held[:_TOP_HOLDINGS]))


@dataclass(frozen=True)
class _Spec:
    """One published metric: its key, its fixed unit, and how it is computed."""

    key: str
    unit: str
    measure: Callable[[Book, MetricInputs], Measurement]
    method: str


_SPECS: tuple[_Spec, ...] = (
    _Spec(
        key="expected_return",
        unit=DECIMAL,
        measure=_expected_return,
        method=(
            "Weighted sum of the supplied annual expected returns over the "
            "book's asset weights, with the cash leg earning nothing."
        ),
    ),
    _Spec(
        key="volatility",
        unit=DECIMAL,
        measure=_volatility,
        method=(
            "Square root of w' * covariance * w, using the supplied or derived "
            "90-day correlations and the supplied annual volatilities, already annual."
        ),
    ),
    _Spec(
        key="sharpe_ratio",
        unit=RATIO,
        measure=_sharpe_ratio,
        method=(
            "(Expected return - risk-free rate) / volatility, with both inputs "
            "annual and the rate taken from the configuration."
        ),
    ),
    _Spec(
        key="sortino_ratio",
        unit=RATIO,
        measure=_sortino_ratio,
        method=(
            "(Expected return - the configured minimum acceptable return) / "
            "downside deviation, where downside deviation is the annualised "
            "root-mean-square of the periods that fell short of the acceptable "
            "return, over the aligned supplied series at the book's weights."
        ),
    ),
    _Spec(
        key="max_drawdown_estimate",
        unit=DECIMAL,
        measure=_max_drawdown,
        method=(
            "Largest peak-to-trough decline of the fixed-weight equity curve "
            "compounded from the aligned supplied simple-return series, "
            "reported as a positive loss magnitude."
        ),
    ),
    _Spec(
        key="tracking_error_vs_benchmark",
        unit=DECIMAL,
        measure=_tracking_error,
        method=(
            "Square root of active' * covariance * active, where the active "
            "weights are the book's asset weights minus the benchmark weights."
        ),
    ),
    _Spec(
        key="beta",
        unit=RATIO,
        measure=_beta,
        method=(
            "Weighted sum of the asset betas (supplied or derived), with the "
            "cash leg carrying zero beta."
        ),
    ),
    _Spec(
        key="concentration_risk",
        unit=DECIMAL,
        measure=_concentration,
        method=(
            "Sum of the weights of the five largest holdings, so a book spread "
            "over fewer than five names reports the whole invested weight."
        ),
    ),
)


def _method(base: str, reasons: Sequence[Diagnostic]) -> str:
    if not reasons:
        return base
    missing = "; ".join(reason.message for reason in reasons)
    return f"{base} The value is null because {missing}."


def _comparison(
    spec: _Spec,
    pre: Measurement,
    post: Measurement,
) -> tuple[MetricComparison, list[Diagnostic]]:
    reasons = [item.reason for item in (pre, post) if item.reason is not None]
    delta = (
        None
        if pre.value is None or post.value is None
        else post.value - pre.value
    )
    return (
        MetricComparison(
            pre=pre.value,
            post=post.value,
            delta=delta,
            unit=spec.unit,
            method=_method(spec.method, reasons),
        ),
        reasons,
    )


def compare(
    pre: Book,
    post: Book,
    inputs: MetricInputs,
) -> MetricsReport:
    """Compute every implemented metric for both books (P4.1a)."""

    if pre.tickers != post.tickers or pre.tickers != inputs.tickers:
        raise ValueError("metric books must share the universe order")

    values: dict[str, MetricComparison] = {}
    reasons: list[Diagnostic] = []
    for spec in _SPECS:
        before = spec.measure(pre, inputs)
        after = spec.measure(post, inputs)
        comparison, found = _comparison(spec, before, after)
        values[spec.key] = comparison
        reasons.extend(found)
    return MetricsReport(values=values, diagnostics=distinct_diagnostics(reasons))


@dataclass(frozen=True)
class SectorRow:
    """One sector, in both books and in the benchmark."""

    sector: str
    pre: float
    post: float
    benchmark: float | None
    pre_delta_vs_benchmark: float | None
    post_delta_vs_benchmark: float | None
    delta: float


@dataclass(frozen=True)
class SectorReport:
    """Sector weights for the union of the book's sectors, in name order."""

    rows: tuple[SectorRow, ...]
    diagnostics: tuple[Diagnostic, ...]


@dataclass(frozen=True)
class FactorRow:
    """One factor's exposure in both books, with the weight it covers."""

    pre: float | None
    post: float | None
    delta: float | None
    coverage_pre: float
    coverage_post: float
    method: str


@dataclass(frozen=True)
class FactorReport:
    """The six factor exposures in contract order."""

    rows: Mapping[str, FactorRow]
    diagnostics: tuple[Diagnostic, ...]

    def row(self, name: str) -> FactorRow:
        return self.rows[name]


@dataclass(frozen=True)
class Analysis:
    """Everything Phase 4 measures about one proposal."""

    metrics: MetricsReport
    sectors: SectorReport
    factors: FactorReport
    diagnostics: tuple[Diagnostic, ...]


def _is_exposed(
    pre_weight: float,
    post_weight: float,
    benchmark_weight: float | None,
) -> bool:
    """True when at least one of the three views holds this sector."""

    return (
        pre_weight != 0.0
        or post_weight != 0.0
        or (benchmark_weight not in (None, 0.0))
    )


def _by_sector(book: Book, sectors: Sequence[str]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for sector, weight in zip(sectors, book.asset_weights, strict=True):
        totals[sector] = totals.get(sector, 0.0) + weight
    return totals


def sector_exposures(
    pre: Book,
    post: Book,
    inputs: MetricInputs,
) -> SectorReport:
    """Weight per sector for both books, with the benchmark where supplied.

    The union is the sectors either book holds plus the sectors the benchmark
    holds: normalization takes each asset's sector as the single source, so the
    benchmark cannot name a sector the universe does not carry (``Agent.md`` §5),
    and a sector nobody holds is not a comparison worth publishing.
    """

    if pre.tickers != inputs.tickers or post.tickers != inputs.tickers:
        raise ValueError("sector exposure needs one universe order")
    if len(inputs.sectors) != len(inputs.tickers):
        raise ValueError("sector exposure needs one sector per asset")

    before = _by_sector(pre, inputs.sectors)
    after = _by_sector(post, inputs.sectors)
    benchmark = (
        None
        if inputs.benchmark is None
        else _by_sector(
            Book(
                tickers=inputs.tickers,
                asset_weights=inputs.benchmark,
                cash_weight=0.0,
            ),
            inputs.sectors,
        )
    )

    rows: list[SectorRow] = []
    for sector in sorted(before.keys() | after.keys()):
        pre_weight = before.get(sector, 0.0)
        post_weight = after.get(sector, 0.0)
        benchmark_weight = None if benchmark is None else benchmark.get(sector, 0.0)
        if not _is_exposed(pre_weight, post_weight, benchmark_weight):
            # A universe sector that neither book nor the benchmark holds is not
            # part of the union §4.3 asks for; a row of three zeros would claim
            # a comparison nobody made.
            continue
        rows.append(
            SectorRow(
                sector=sector,
                pre=pre_weight,
                post=post_weight,
                benchmark=benchmark_weight,
                pre_delta_vs_benchmark=None
                if benchmark_weight is None
                else pre_weight - benchmark_weight,
                post_delta_vs_benchmark=None
                if benchmark_weight is None
                else post_weight - benchmark_weight,
                delta=post_weight - pre_weight,
            )
        )
    reasons = (
        ()
        if benchmark is not None
        else (
            Diagnostic(
                code=ErrorCode.MISSING_BENCHMARK,
                message=_BENCHMARK_ABSENT,
                field_path="benchmark",
            ),
        )
    )
    return SectorReport(rows=tuple(rows), diagnostics=reasons)


def _factor_value(
    book: Book,
    scores: tuple[float | None, ...],
    name: str,
) -> tuple[float | None, float, Diagnostic | None]:
    """One factor's exposure, its coverage, and why it is null if it is.

    The value is the weight-weighted sum over the book, with cash contributing
    zero — the same quantity a `MIN_FACTOR_EXPOSURE` or `MAX_FACTOR_EXPOSURE`
    limit is evaluated against, because a published exposure that disagreed with
    the compliance check would have the response contradict itself. Dividing by
    the covered weight would make the two differ by the cash share.
    """

    pairs = zip(book.asset_weights, scores, strict=True)
    covered = sum(weight for weight, score in pairs if score is not None)
    held_without_score = any(
        score is None
        for weight, score in zip(book.asset_weights, scores, strict=True)
        if weight > 0.0
    )
    if held_without_score:
        return (
            None,
            covered,
            Diagnostic(
                code=ErrorCode.MISSING_FACTOR_EXPOSURE,
                message=(
                    "market_data.assets: a factor score is missing for an "
                    f"asset a book holds, so the {name} exposure is null for "
                    "the book holding it"
                ),
                field_path="assets",
            ),
        )
    total = sum(
        weight * score
        for weight, score in zip(book.asset_weights, scores, strict=True)
        if score is not None
    )
    return total, covered, None


def factor_exposures(
    pre: Book,
    post: Book,
    inputs: MetricInputs,
) -> FactorReport:
    """The six factor exposures, null unless coverage is complete.

    Coverage is the weight that carries a score, so a partially scored book
    reports how much of it is covered but never a number pretending to describe
    the whole. The value itself is the summed weight-times-score over the book,
    with cash contributing zero: it is the weight of the book exposed to the
    factor, which is the quantity a factor limit constrains, so the published
    figure and the compliance verdict cannot disagree about a cash-diluted book.
    """

    rows: dict[str, FactorRow] = {}
    reasons: list[Diagnostic] = []
    for name in FACTOR_NAMES:
        scores = inputs.factor_scores.get(name)
        if scores is None:
            scores = tuple(None for _ in inputs.tickers)
        before, coverage_pre, pre_reason = _factor_value(pre, scores, name)
        after, coverage_post, post_reason = _factor_value(post, scores, name)
        found = [item for item in (pre_reason, post_reason) if item is not None]
        reasons.extend(found)
        rows[name] = FactorRow(
            pre=before,
            post=after,
            delta=None if before is None or after is None else after - before,
            coverage_pre=coverage_pre,
            coverage_post=coverage_post,
            method=_method(
                "Weight of the book exposed to the factor: each held asset's "
                "weight times its supplied score, with cash contributing zero "
                "and the figure reported only when every held asset carries a "
                "score.",
                found,
            ),
        )
    return FactorReport(rows=rows, diagnostics=distinct_diagnostics(reasons))


def analyse(pre: Book, post: Book, inputs: MetricInputs) -> Analysis:
    """Measure one proposal: metrics, sector weights, and factor exposures."""

    metrics = compare(pre, post, inputs)
    sectors = sector_exposures(pre, post, inputs)
    factors = factor_exposures(pre, post, inputs)
    return Analysis(
        metrics=metrics,
        sectors=sectors,
        factors=factors,
        diagnostics=distinct_diagnostics(
            (*metrics.diagnostics, *sectors.diagnostics, *factors.diagnostics)
        ),
    )
