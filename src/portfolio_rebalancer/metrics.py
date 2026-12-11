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
Tolerance                       a weight at or below
                                ``numerical_tolerances.weight_sum`` contributes
                                nothing, so a rounding residue never turns a
                                complete metric into an unavailable one.
==============================  =============================================

Every function here is pure: it reads the two books and the supplied inputs and
returns numbers plus reasons. Nothing raises for absent data and nothing decides
a response status.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.models import Diagnostic
from portfolio_rebalancer.normalization import NormalizedPortfolio, NormalizedState
from portfolio_rebalancer.validation import ValidatedInputs

if TYPE_CHECKING:
    from portfolio_rebalancer.verification import PostTradeState

DECIMAL = "DECIMAL"
RATIO = "RATIO"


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
    tolerance: float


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
        betas=tuple(float(assets[ticker].beta) for ticker in tickers),
        covariance=None if covariance is None else covariance.values,
        benchmark=None
        if state.portfolio.universe.benchmark_weights is None
        else tuple(
            float(state.portfolio.universe.benchmark_weights.get(ticker, 0.0))
            for ticker in tickers
        ),
        risk_free_rate_annual=config.risk_free_rate_annual,
        tolerance=config.numerical_tolerances.weight_sum,
    )


def _held(book: Book, tolerance: float) -> list[tuple[int, float]]:
    """Return ``(index, weight)`` for every asset whose weight is material."""

    return [
        (index, weight)
        for index, weight in enumerate(book.asset_weights)
        if abs(weight) > tolerance
    ]


def _expected_return(book: Book, inputs: MetricInputs) -> Measurement:
    """Weighted sum of the supplied annual expected returns; cash earns nothing."""

    held = _held(book, inputs.tolerance)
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
    variance = float(weights @ inputs.covariance @ weights)
    if not math.isfinite(variance):
        return _unavailable(
            ErrorCode.METRIC_NOT_FINITE,
            "the weighted variance is not a finite number, so the portfolio "
            "volatility cannot be reported",
            "assets",
        )
    # A covariance that passed the PSD gate can still leave a negative variance
    # of the order of float round-off; that is zero risk, not a missing number.
    return Measurement(0.0 if variance <= 0.0 else math.sqrt(variance))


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
    """Weighted sum of the supplied asset betas; cash has zero beta."""

    return Measurement(
        sum(
            weight * inputs.betas[index]
            for index, weight in _held(book, inputs.tolerance)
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
            "portfolio_state: no benchmark weights were supplied, so tracking "
            "error has nothing to measure against",
            "benchmark",
        )
    active = np.asarray(book.asset_weights, dtype=np.float64) - np.asarray(
        inputs.benchmark, dtype=np.float64
    )
    variance = float(active @ inputs.covariance @ active)
    if not math.isfinite(variance):
        return _unavailable(
            ErrorCode.METRIC_NOT_FINITE,
            "the active variance is not a finite number, so tracking error "
            "cannot be reported",
            "benchmark",
        )
    return Measurement(0.0 if variance <= 0.0 else math.sqrt(variance))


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
            "Square root of w' * covariance * w, using the supplied 90-day "
            "correlations and annual volatilities, already annual."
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
        key="beta",
        unit=RATIO,
        measure=_beta,
        method=(
            "Weighted sum of the supplied asset betas, with the cash leg "
            "carrying zero beta."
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


def _distinct(reasons: Sequence[Diagnostic]) -> tuple[Diagnostic, ...]:
    """Keep the first occurrence of each condition, so one absence is one line."""

    seen: set[tuple[str, str, str | None]] = set()
    ordered: list[Diagnostic] = []
    for reason in reasons:
        key = (reason.code.value, reason.message, reason.field_path)
        if key in seen:
            continue
        seen.add(key)
        ordered.append(reason)
    return tuple(ordered)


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
    return MetricsReport(values=values, diagnostics=_distinct(reasons))
