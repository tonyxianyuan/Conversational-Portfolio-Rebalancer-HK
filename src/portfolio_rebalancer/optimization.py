"""The continuous problem: aligned matrices, box bounds, and the cash leg.

Decisions this module owns, fixed here so later stages do not re-litigate them:

==============================  =============================================
Question                        Rule
==============================  =============================================
Asset order                     ``portfolio.universe.tickers`` — alphabetical,
                                the order normalization, feasibility, and every
                                response object already use.
Matrix alignment                by ticker name, never by position. The
                                correlation matrix may arrive in any order, so
                                a silent transpose would give every asset
                                someone else's variance and raise nothing.
Cash                            an explicit leg with zero return and zero
                                variance, bounded by the cash constraints: a
                                decision variable, not whatever the invested
                                weights leave over. The contract bounds cash
                                like an asset, and this keeps "minimise
                                volatility" honest — cash is the only riskless
                                item, so the cash cap is what keeps the
                                portfolio invested.
Bounds                          ``feasibility.position_box`` and ``cash_box``:
                                the one projection that turns an exclusion into
                                ``[0, 0]``, so no stage sees a different box.
Sum-to-one                      the box must be able to hold the whole budget
                                and today's weights must already hold it. Both
                                are checked before a solver is asked anything.
==============================  =============================================
"""

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

import numpy as np
from numpy.typing import NDArray

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraints import ParsedConstraint
from portfolio_rebalancer.feasibility import cash_box, position_box
from portfolio_rebalancer.models import (
    Asset,
    Diagnostic,
    ObjectiveType,
    PipelineFailure,
    PipelineStatus,
)
from portfolio_rebalancer.normalization import NormalizedState
from portfolio_rebalancer.numerical import CovarianceResult
from portfolio_rebalancer.validation import ValidatedInputs

# §4.0's "required data by objective" table, as three sets. An objective that
# needs a matrix but is not listed here would reach the solver without one, so
# the table is stated once instead of being inferred from field presence.
_NEEDS_COVARIANCE = frozenset(
    {
        ObjectiveType.MINIMIZE_VOLATILITY,
        ObjectiveType.MAXIMIZE_SHARPE,
        ObjectiveType.MINIMIZE_TRACKING_ERROR,
    }
)
_NEEDS_EXPECTED_RETURNS = frozenset(
    {ObjectiveType.MAXIMIZE_SHARPE, ObjectiveType.TARGET_RETURN}
)
_NEEDS_BENCHMARK = frozenset({ObjectiveType.MINIMIZE_TRACKING_ERROR})


@dataclass(frozen=True)
class CashLeg:
    """Cash as a decision variable: today's weight and the admissible range."""

    current_weight: float
    floor: float
    cap: float


@dataclass(frozen=True)
class OptimizationProblem:
    """What to optimise, over which assets, within which limits.

    ``constraints`` is the request's whole limit set, not only the part the box
    captures: sector, beta, factor, top-five, tracking, turnover, and trade-count
    limits are not per-asset rows, so they travel with the problem for whichever
    stage can express them. The box is their per-asset projection.

    ``covariance`` is present for every objective that needs a risk model and
    ``expected_returns`` for the two that read returns; ``None`` elsewhere is the
    contract's own answer, not missing data, which is why the builder refuses a
    risk objective without a matrix rather than filling one in.
    """

    objective: ObjectiveType
    tickers: tuple[str, ...]
    current_weights: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    cash: CashLeg
    tolerance: float
    covariance: NDArray[np.float64] | None = None
    expected_returns: NDArray[np.float64] | None = None
    benchmark_weights: NDArray[np.float64] | None = None
    constraints: tuple[ParsedConstraint, ...] = ()


def _failure(
    code: ErrorCode,
    status: PipelineStatus,
    message: str,
    field_path: str | None,
) -> PipelineFailure:
    return PipelineFailure(
        status=status,
        diagnostics=(Diagnostic(code=code, message=message, field_path=field_path),),
    )


def _index_order(
    source: Sequence[str],
    target: Sequence[str],
) -> NDArray[np.intp] | PipelineFailure:
    """Return the permutation that reads ``source`` in ``target`` order."""

    position = {ticker: place for place, ticker in enumerate(source)}
    missing = [ticker for ticker in target if ticker not in position]
    if missing:
        return _failure(
            ErrorCode.CORRELATION_UNIVERSE_MISMATCH,
            "NUMERICAL_ERROR",
            "the covariance matrix does not name every universe ticker: "
            + ", ".join(missing),
            "correlation_matrix_90d.tickers",
        )
    return np.array([position[ticker] for ticker in target], dtype=np.intp)


def _aligned_covariance(
    covariance: CovarianceResult,
    tickers: Sequence[str],
) -> NDArray[np.float64] | PipelineFailure:
    """Reorder the covariance into universe order, checking its shape first.

    Both axes are permuted by the same index, which is the whole point: a
    one-sided permutation is symmetric in shape and wrong in every number.
    """

    size = len(covariance.tickers)
    if covariance.values.shape != (size, size):
        return _failure(
            ErrorCode.INVALID_CORRELATION_MATRIX,
            "NUMERICAL_ERROR",
            f"the covariance matrix has shape {covariance.values.shape} for "
            f"{size} tickers; it must be square",
            "correlation_matrix_90d.values",
        )
    order = _index_order(covariance.tickers, tickers)
    if isinstance(order, PipelineFailure):
        return order
    return covariance.values[np.ix_(order, order)]


def _expected_returns(
    assets: Sequence[Asset],
    tickers: Sequence[str],
) -> NDArray[np.float64] | PipelineFailure:
    """Return the supplied expected returns in universe order, or the gap."""

    by_ticker = {asset.ticker: asset.expected_return_annual for asset in assets}
    missing = [ticker for ticker in tickers if by_ticker.get(ticker) is None]
    if missing:
        return _failure(
            ErrorCode.MISSING_EXPECTED_RETURN,
            "DATA_INSUFFICIENT",
            "market_data.assets: expected_return_annual is missing for "
            + ", ".join(missing)
            + ", so the objective cannot be optimised",
            "assets",
        )
    return np.array([by_ticker[ticker] for ticker in tickers], dtype=np.float64)


def _assert_aligned(problem: OptimizationProblem) -> None:
    """Guard the invariant that every array follows the ticker axis.

    The arrays are built from ``problem.tickers`` in this module, so a mismatch
    can only mean someone assembled a problem by hand. It is still checked here,
    because the failure a misaligned matrix produces is not an exception but a
    well-formed answer about the wrong assets.
    """

    size = len(problem.tickers)
    arrays: list[tuple[str, NDArray[np.float64] | None, tuple[int, ...]]] = [
        ("current_weights", problem.current_weights, (size,)),
        ("lower", problem.lower, (size,)),
        ("upper", problem.upper, (size,)),
        ("covariance", problem.covariance, (size, size)),
        ("expected_returns", problem.expected_returns, (size,)),
        ("benchmark_weights", problem.benchmark_weights, (size,)),
    ]
    for name, values, expected in arrays:
        if values is not None and values.shape != expected:
            raise AssertionError(
                f"the {name} array has shape {values.shape}, not {expected}; "
                "every array must follow the universe axis"
            )


def _check_budget(problem: OptimizationProblem) -> PipelineFailure | None:
    """Verify today's weights hold the budget and that the box can reach it.

    Feasibility proves both from Decimal arithmetic before this runs, so a
    failure here means the two stages disagree. It is still checked: the solver
    would otherwise receive a program whose only fault is our own bookkeeping.
    """

    total = float(problem.current_weights.sum()) + problem.cash.current_weight
    if abs(total - 1.0) > problem.tolerance:
        return _failure(
            ErrorCode.BUDGET_IDENTITY_VIOLATED,
            "NUMERICAL_ERROR",
            f"current weights and cash sum to {total}, not 1",
            None,
        )

    floor = float(problem.lower.sum()) + problem.cash.floor
    if floor > 1.0 + problem.tolerance:
        return _failure(
            ErrorCode.CONSTRAINTS_INFEASIBLE,
            "INFEASIBLE",
            "the position floors and the cash floor require at least "
            f"{floor} of the portfolio",
            "structured_constraints",
        )

    ceiling = float(problem.upper.sum()) + problem.cash.cap
    if ceiling < 1.0 - problem.tolerance:
        return _failure(
            ErrorCode.CONSTRAINTS_INFEASIBLE,
            "INFEASIBLE",
            "the position caps and the cash cap allow at most "
            f"{ceiling} of the portfolio",
            "structured_constraints",
        )
    return None


def build_problem(
    state: NormalizedState,
    validated: ValidatedInputs,
    constraints: Sequence[ParsedConstraint],
    objective: ObjectiveType,
) -> OptimizationProblem | PipelineFailure:
    """Assemble the continuous program, or the failure §4.0 owes the objective."""

    portfolio = state.portfolio
    tickers = portfolio.universe.tickers

    covariance: NDArray[np.float64] | None = None
    if objective in _NEEDS_COVARIANCE:
        if state.covariance is None:
            return _failure(
                ErrorCode.MISSING_VOLATILITY,
                "DATA_INSUFFICIENT",
                "market_data.assets: annual volatility is missing for at least "
                "one universe asset, so the covariance matrix the objective "
                "needs was not built",
                "assets",
            )
        aligned = _aligned_covariance(state.covariance, tickers)
        if isinstance(aligned, PipelineFailure):
            return aligned
        covariance = aligned

    expected: NDArray[np.float64] | None = None
    if objective in _NEEDS_EXPECTED_RETURNS:
        resolved = _expected_returns(validated.market_data.assets, tickers)
        if isinstance(resolved, PipelineFailure):
            return resolved
        expected = resolved

    benchmark: NDArray[np.float64] | None = None
    if objective in _NEEDS_BENCHMARK:
        weights = portfolio.universe.benchmark_weights
        if weights is None:
            return _failure(
                ErrorCode.MISSING_BENCHMARK,
                "DATA_INSUFFICIENT",
                "portfolio_state: benchmark.weights is required to optimise "
                "against a benchmark",
                "benchmark",
            )
        benchmark = np.array(
            [float(weights.get(ticker, Decimal(0))) for ticker in tickers]
        )

    floors, caps = position_box(constraints)
    cash_floor, cash_cap = cash_box(constraints)
    held = {position.ticker: position.weight for position in portfolio.positions}

    problem = OptimizationProblem(
        objective=objective,
        tickers=tickers,
        current_weights=np.array(
            [float(held.get(ticker, Decimal(0))) for ticker in tickers]
        ),
        lower=np.array(
            [float(floors.get(ticker, Decimal(0))) for ticker in tickers]
        ),
        upper=np.array([float(caps.get(ticker, Decimal(1))) for ticker in tickers]),
        cash=CashLeg(
            current_weight=float(portfolio.cash_weight),
            floor=float(cash_floor),
            cap=float(cash_cap),
        ),
        tolerance=float(
            validated.calculation_config.numerical_tolerances.weight_sum
        ),
        covariance=covariance,
        expected_returns=expected,
        benchmark_weights=benchmark,
        constraints=tuple(constraints),
    )

    _assert_aligned(problem)
    failure = _check_budget(problem)
    if failure is not None:
        return failure
    return problem
