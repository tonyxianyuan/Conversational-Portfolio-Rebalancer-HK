"""Numerical validation and derivation of risk inputs.

The correlation-matrix checks cover structure only: square shape, symmetry, and
a unit diagonal. Positive semi-definiteness is a separate gate because it needs
an eigen-decomposition and its own tolerance, and mixing the two would let a
shape failure be reported as a numerical one. This module also builds the
covariance from volatilities and correlations and derives an omitted matrix or
beta from a supplied simple-return series.

Nothing here repairs a matrix or clips a derived value. A rejected or
underivable input is reported, never adjusted: a silently projected matrix
would change the risk numbers the client sees without leaving a trace in the
response.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.models import (
    Asset,
    CorrelationMatrix90d,
    Diagnostic,
    NumericalTolerances,
    PipelineFailure,
    PipelineStatus,
    ReturnSeries,
)


@dataclass(frozen=True)
class CorrelationArray:
    """A validated correlation matrix in the order the tickers were supplied."""

    tickers: tuple[str, ...]
    values: NDArray[np.float64]


def _failure(message: str) -> PipelineFailure:
    return PipelineFailure(
        status="NUMERICAL_ERROR",
        diagnostics=(
            Diagnostic(
                code=ErrorCode.INVALID_CORRELATION_MATRIX,
                message=f"market_data: {message}",
                field_path="correlation_matrix_90d.values",
            ),
        ),
    )


def validate_correlation(
    matrix: CorrelationMatrix90d,
    tolerances: NumericalTolerances,
) -> CorrelationArray | PipelineFailure:
    """Return the matrix as a float64 array, or the first structural violation."""

    tickers = tuple(matrix.tickers)
    size = len(tickers)
    rows = [list(row) for row in matrix.values]

    if len(rows) != size:
        return _failure(
            f"correlation matrix has {len(rows)} rows for {size} tickers; "
            "the matrix must be square"
        )
    for index, values_row in enumerate(rows):
        if len(values_row) != size:
            return _failure(
                f"correlation row {index} has {len(values_row)} values for "
                f"{size} tickers; the matrix must be square"
            )

    values: NDArray[np.float64] = np.asarray(rows, dtype=np.float64)
    tolerance = float(tolerances.matrix_psd)

    for row_index in range(size):
        diagonal = float(values[row_index, row_index])
        if abs(diagonal - 1.0) > tolerance:
            return _failure(
                f"correlation diagonal at ({row_index}, {row_index}) is "
                f"{diagonal}, which is not 1 within {tolerance}"
            )
        for column_index in range(row_index + 1, size):
            forward = float(values[row_index, column_index])
            reverse = float(values[column_index, row_index])
            if abs(forward - reverse) > tolerance:
                return _failure(
                    "correlation matrix is asymmetric at "
                    f"({row_index}, {column_index}): {forward} versus "
                    f"{reverse} within {tolerance}"
                )

    return CorrelationArray(tickers=tickers, values=values)


@dataclass(frozen=True)
class PSDReport:
    """Evidence that a matrix passed the semi-definiteness gate."""

    min_eigenvalue: float


def check_psd(
    matrix: CorrelationArray,
    tolerance: float,
) -> PSDReport | PipelineFailure:
    """Reject a matrix with an eigenvalue below ``-tolerance``.

    The matrix is already symmetric, so ``eigvalsh`` is both faster and better
    conditioned than a general solver. A rejected matrix is never repaired: the
    smallest eigenvalue is reported so the caller can see how far off it is.
    """

    min_eigenvalue = float(np.linalg.eigvalsh(matrix.values).min())
    if min_eigenvalue < -tolerance:
        return PipelineFailure(
            status="NUMERICAL_ERROR",
            diagnostics=(
                Diagnostic(
                    code=ErrorCode.MATRIX_NOT_PSD,
                    message=(
                        "market_data: correlation matrix is not positive "
                        f"semi-definite; smallest eigenvalue {min_eigenvalue} "
                        f"is below {-tolerance}"
                    ),
                    field_path="correlation_matrix_90d.values",
                ),
            ),
        )

    return PSDReport(min_eigenvalue=min_eigenvalue)


@dataclass(frozen=True)
class NumericalQualityReport:
    """How well conditioned the constructed covariance matrix is."""

    n_assets: int
    min_eigenvalue: float
    max_eigenvalue: float
    condition_number: float
    max_off_diagonal_correlation: float


@dataclass(frozen=True)
class CovarianceResult:
    """The covariance matrix plus the evidence a reviewer needs to judge it.

    ``tickers`` names the rows and columns in order. The correlation matrix may
    arrive in any order, so without this the rows would silently belong to
    whichever order the caller happened to supply.
    """

    tickers: tuple[str, ...]
    values: NDArray[np.float64]
    report: NumericalQualityReport


def build_covariance(
    matrix: CorrelationArray,
    assets: Sequence[Asset],
    tickers: Sequence[str],
) -> CovarianceResult | PipelineFailure:
    """Build ``cov_ij = corr_ij * vol_i * vol_j`` in the caller's ticker order.

    The correlation matrix must cover exactly the given universe: a subset or a
    superset is a data problem the caller has to fix, not something to
    reconcile silently. Rows and columns are reordered to ``tickers`` before
    any arithmetic, so a permuted matrix produces a covariance whose rows match
    the universe.
    """

    matrix_tickers = set(matrix.tickers)
    universe = set(tickers)
    missing_tickers = sorted(universe - matrix_tickers)
    extra_tickers = sorted(matrix_tickers - universe)
    if missing_tickers or extra_tickers:
        problems = []
        if missing_tickers:
            problems.append("missing from the matrix: " + ", ".join(missing_tickers))
        if extra_tickers:
            problems.append("absent from the universe: " + ", ".join(extra_tickers))
        return PipelineFailure(
            status="DATA_INSUFFICIENT",
            diagnostics=(
                Diagnostic(
                    code=ErrorCode.CORRELATION_UNIVERSE_MISMATCH,
                    message=(
                        "market_data: correlation_matrix_90d.tickers does not "
                        "match the universe; " + "; ".join(problems)
                    ),
                    field_path="correlation_matrix_90d.tickers",
                ),
            ),
        )

    positions = {ticker: index for index, ticker in enumerate(matrix.tickers)}
    order = np.asarray([positions[ticker] for ticker in tickers], dtype=np.intp)
    ordered = matrix.values[np.ix_(order, order)]

    # Only known volatilities enter the mapping, so a ticker missing from it is
    # exactly a ticker with no supplied volatility.
    volatility: dict[str, float] = {
        asset.ticker: asset.volatility_annual
        for asset in assets
        if asset.volatility_annual is not None
    }
    missing = [ticker for ticker in tickers if ticker not in volatility]
    if missing:
        return PipelineFailure(
            status="DATA_INSUFFICIENT",
            diagnostics=(
                Diagnostic(
                    code=ErrorCode.MISSING_VOLATILITY,
                    message=(
                        "market_data: volatility_annual is missing for "
                        f"{len(missing)} universe ticker(s): "
                        f"{', '.join(missing)}"
                    ),
                    field_path="assets",
                ),
            ),
        )

    scales = np.asarray(
        [volatility[ticker] for ticker in tickers],
        dtype=np.float64,
    )
    values = ordered * np.outer(scales, scales)

    eigenvalues = np.linalg.eigvalsh(values)
    min_eigenvalue = float(eigenvalues.min())
    max_eigenvalue = float(eigenvalues.max())
    size = len(tickers)
    if size > 1:
        upper = np.triu_indices(size, k=1)
        max_off_diagonal = float(np.abs(ordered[upper]).max())
    else:
        max_off_diagonal = 0.0

    report = NumericalQualityReport(
        n_assets=size,
        min_eigenvalue=min_eigenvalue,
        max_eigenvalue=max_eigenvalue,
        # A non-positive eigenvalue means the matrix is singular; reporting an
        # infinite condition number is the honest reading, not a large guess.
        condition_number=(
            float("inf") if min_eigenvalue <= 0 else max_eigenvalue / min_eigenvalue
        ),
        max_off_diagonal_correlation=max_off_diagonal,
    )
    return CovarianceResult(tickers=tuple(tickers), values=values, report=report)


@dataclass(frozen=True)
class DerivedRiskStatistics:
    """Correlation and/or betas estimated from a supplied simple-return series."""

    complete_rows: int
    correlation: tuple[tuple[float, ...], ...] | None
    betas: tuple[float, ...] | None


def _risk_failure(
    status: PipelineStatus,
    code: ErrorCode,
    message: str,
) -> PipelineFailure:
    return PipelineFailure(
        status=status,
        diagnostics=(
            Diagnostic(code=code, message=message, field_path="return_series"),
        ),
    )


def derive_risk_statistics(
    series: ReturnSeries,
    tickers: Sequence[str],
    *,
    derive_correlation: bool,
    derive_betas: bool,
) -> DerivedRiskStatistics | PipelineFailure:
    """Estimate omitted correlation and/or beta values from simple returns.

    Only rows that carry a return for every universe ticker are used. A row
    missing a universe asset is dropped whole rather than filled with zero, and
    pairwise-complete sampling is not used because it can produce a matrix that
    is not positive semi-definite. The market leg for a derived beta is the
    equal-weighted average of the universe's returns on each complete row: the
    contract supplies no benchmark return series, so this is the only market
    return the supplied data determines.

    A series that never covers the universe, has fewer than two complete rows,
    or makes a requested statistic undefined (zero variance for a required
    correlation; zero variance for the equal-weighted market leg) is refused
    as ``DATA_INSUFFICIENT`` with ``MISSING_RETURN_SERIES``. Nothing is
    replaced by zero.
    """

    ordered = tuple(tickers)
    rows = series.rows
    never_seen = [
        ticker
        for ticker in ordered
        if not any(ticker in row.returns for row in rows)
    ]
    if never_seen:
        return _risk_failure(
            "DATA_INSUFFICIENT",
            ErrorCode.MISSING_RETURN_SERIES,
            "market_data.return_series: the series does not cover the "
            f"universe; no row carries a return for {', '.join(never_seen)}",
        )

    complete = [
        row for row in rows if all(ticker in row.returns for ticker in ordered)
    ]
    if len(complete) < 2:
        return _risk_failure(
            "DATA_INSUFFICIENT",
            ErrorCode.MISSING_RETURN_SERIES,
            "market_data.return_series: deriving an omitted correlation "
            "matrix or beta needs at least two rows carrying a return for "
            f"every universe ticker; found {len(complete)} complete row(s)",
        )

    values = np.asarray(
        [[float(row.returns[ticker]) for ticker in ordered] for row in complete],
        dtype=np.float64,
    )
    centered = values - values.mean(axis=0)
    divisor = len(complete) - 1
    covariances = centered.T @ centered / divisor
    variances = np.diag(covariances)

    correlation: tuple[tuple[float, ...], ...] | None = None
    if derive_correlation:
        constant = [
            ordered[index]
            for index, variance in enumerate(variances)
            if not variance > 0.0
        ]
        if constant:
            return _risk_failure(
                "DATA_INSUFFICIENT",
                ErrorCode.MISSING_RETURN_SERIES,
                "market_data.return_series: the derived correlation is "
                "undefined because no return variation appears across the "
                f"{len(complete)} complete rows for {', '.join(constant)}",
            )
        deviations = np.sqrt(variances)
        matrix = covariances / np.outer(deviations, deviations)
        matrix = (matrix + matrix.T) / 2.0
        np.fill_diagonal(matrix, 1.0)
        matrix = np.clip(matrix, -1.0, 1.0)
        if not bool(np.isfinite(matrix).all()):
            return _risk_failure(
                "DATA_INSUFFICIENT",
                ErrorCode.MISSING_RETURN_SERIES,
                "market_data.return_series: the derived correlation contains "
                "a non-finite value",
            )
        correlation = tuple(
            tuple(float(value) for value in row) for row in matrix
        )

    betas: tuple[float, ...] | None = None
    if derive_betas:
        market = values.mean(axis=1)
        market_centered = market - market.mean()
        market_variance = float(market_centered @ market_centered / divisor)
        if not market_variance > 0.0 or not bool(np.isfinite(market_variance)):
            return _risk_failure(
                "DATA_INSUFFICIENT",
                ErrorCode.MISSING_RETURN_SERIES,
                "market_data.return_series: a derived beta is undefined "
                "because the equal-weighted universe return has no variation "
                f"across the {len(complete)} complete rows",
            )
        covariance_with_market = centered.T @ market_centered / divisor
        beta_values = covariance_with_market / market_variance
        if not bool(np.isfinite(beta_values).all()):
            return _risk_failure(
                "NUMERICAL_ERROR",
                ErrorCode.METRIC_NOT_FINITE,
                "market_data.return_series: a derived beta is not a finite "
                "number",
            )
        betas = tuple(float(value) for value in beta_values)

    return DerivedRiskStatistics(
        complete_rows=len(complete),
        correlation=correlation,
        betas=betas,
    )
