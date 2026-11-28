"""Numerical validation of the supplied 90-day correlation matrix.

This stage checks structure only: square shape, symmetry, and a unit diagonal.
Positive semi-definiteness is a separate gate because it needs an
eigen-decomposition and its own tolerance, and mixing the two would let a shape
failure be reported as a numerical one.

Nothing here repairs a matrix. A rejected matrix is reported, never adjusted:
a silently projected matrix would change the risk numbers the client sees
without leaving a trace in the response.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.models import (
    CorrelationMatrix90d,
    Diagnostic,
    NumericalTolerances,
    PipelineFailure,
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
