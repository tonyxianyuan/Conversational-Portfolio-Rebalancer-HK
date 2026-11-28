"""Normalization: the ticker universe, the portfolio, and freshness.

Decisions this module owns, fixed here so later stages do not re-litigate them:

==============================  =============================================
Question                        Rule
==============================  =============================================
Universe                        every ``market_data.assets`` ticker, sorted
                                alphabetically.
Holding outside the universe    already rejected by boundary validation; this
                                module only asserts the invariant.
Benchmark weight on a ticker    ``INPUT_ERROR`` / ``BENCHMARK_UNKNOWN_TICKER``.
outside the universe
Benchmark weight sum above      ``INPUT_ERROR`` /
``1 + weight_sum``              ``BENCHMARK_WEIGHT_SUM_INVALID``.
Benchmark sector rows           only benchmark tickers that map to a portfolio
                                ``sector`` take part. If any does not map, the
                                comparison is skipped with
                                ``BENCHMARK_SECTOR_UNRECONCILED``; if all map
                                and a sector differs by more than the
                                ``constraint`` tolerance, ``INPUT_ERROR`` /
                                ``BENCHMARK_SECTOR_MISMATCH``.
==============================  =============================================

Each entry point returns either its value or ``PipelineFailure``. No function
here raises for a data problem and none decides the final response status: that
mapping belongs to the response contract, not to normalization.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.models import (
    Benchmark,
    Diagnostic,
    PipelineFailure,
    PortfolioState,
)
from portfolio_rebalancer.money import to_decimal
from portfolio_rebalancer.validation import ValidatedInputs


@dataclass(frozen=True)
class Universe:
    """The tradable universe and the benchmark view aligned to it."""

    tickers: tuple[str, ...]
    sector_by_ticker: Mapping[str, str]
    benchmark_weights: Mapping[str, Decimal] | None
    warnings: tuple[Diagnostic, ...] = field(default=())


def _assert_holdings_are_priced(
    portfolio: PortfolioState,
    universe: set[str],
) -> None:
    """Guard the invariant that boundary validation already enforces."""

    unpriced = sorted(
        position.ticker
        for position in portfolio.positions
        if position.ticker not in universe
    )
    if unpriced:
        raise AssertionError(
            "validation admitted positions absent from market data: "
            f"{', '.join(unpriced)}"
        )


def _sector_weight(mapping: Mapping[str, float], sector: str) -> Decimal:
    # An absent sector key means zero exposure to that sector, not unknown data:
    # the document lists every sector it reports.
    return to_decimal(mapping[sector]) if sector in mapping else Decimal(0)


def _reconcile_sectors(
    benchmark: Benchmark,
    weights: Mapping[str, Decimal],
    sector_by_ticker: Mapping[str, str],
    tolerance: Decimal,
) -> PipelineFailure | tuple[Diagnostic, ...]:
    exposures = benchmark.sector_exposures
    if exposures is None:
        return ()

    if any(ticker not in sector_by_ticker for ticker in weights):
        return (
            Diagnostic(
                code=ErrorCode.BENCHMARK_SECTOR_UNRECONCILED,
                message=(
                    "portfolio_state: benchmark sector exposures cannot be "
                    "reconciled because a benchmark holding has no portfolio "
                    "sector mapping; both views are kept as supplied"
                ),
                field_path="benchmark.sector_exposures",
            ),
        )

    derived: dict[str, Decimal] = {}
    for ticker, weight in weights.items():
        sector = sector_by_ticker[ticker]
        derived[sector] = derived.get(sector, Decimal(0)) + weight

    mismatches = [
        f"{sector}: declared={_sector_weight(exposures, sector)} "
        f"derived={derived.get(sector, Decimal(0))}"
        for sector in sorted(set(derived) | set(exposures))
        if abs(derived.get(sector, Decimal(0)) - _sector_weight(exposures, sector))
        > tolerance
    ]
    if not mismatches:
        return ()

    return PipelineFailure(
        status="INPUT_ERROR",
        diagnostics=(
            Diagnostic(
                code=ErrorCode.BENCHMARK_SECTOR_MISMATCH,
                message=(
                    "portfolio_state: benchmark sector exposures disagree with "
                    f"the weights: {'; '.join(mismatches)}"
                ),
                field_path="benchmark.sector_exposures",
            ),
        ),
    )


def build_universe(validated: ValidatedInputs) -> Universe | PipelineFailure:
    """Return the sorted universe plus the benchmark aligned to it."""

    market = validated.market_data
    portfolio = validated.portfolio_state

    tickers = tuple(sorted(asset.ticker for asset in market.assets))
    universe = set(tickers)
    _assert_holdings_are_priced(portfolio, universe)

    sector_by_ticker = {
        position.ticker: position.sector for position in portfolio.positions
    }
    benchmark = portfolio.benchmark
    if benchmark is None:
        return Universe(
            tickers=tickers,
            sector_by_ticker=sector_by_ticker,
            benchmark_weights=None,
        )

    weights = {
        ticker: to_decimal(weight) for ticker, weight in benchmark.weights.items()
    }
    unknown = sorted(set(weights) - universe)
    if unknown:
        return PipelineFailure(
            status="INPUT_ERROR",
            diagnostics=(
                Diagnostic(
                    code=ErrorCode.BENCHMARK_UNKNOWN_TICKER,
                    message=(
                        "portfolio_state: benchmark.weights names tickers absent "
                        f"from market_data.assets: {', '.join(unknown)}"
                    ),
                    field_path="benchmark.weights",
                ),
            ),
        )

    tolerances = validated.calculation_config.numerical_tolerances
    weight_sum_tolerance = to_decimal(tolerances.weight_sum)
    total = sum(weights.values(), Decimal(0))
    if total > 1 + weight_sum_tolerance:
        return PipelineFailure(
            status="INPUT_ERROR",
            diagnostics=(
                Diagnostic(
                    code=ErrorCode.BENCHMARK_WEIGHT_SUM_INVALID,
                    message=(
                        f"portfolio_state: benchmark.weights sums to {total}, "
                        f"above the 1 + {weight_sum_tolerance} limit"
                    ),
                    field_path="benchmark.weights",
                ),
            ),
        )

    reconciled = _reconcile_sectors(
        benchmark,
        weights,
        sector_by_ticker,
        to_decimal(tolerances.constraint),
    )
    if isinstance(reconciled, PipelineFailure):
        return reconciled

    return Universe(
        tickers=tickers,
        sector_by_ticker=sector_by_ticker,
        benchmark_weights=weights,
        warnings=reconciled,
    )
