"""The continuous problem: aligned matrices, the box, and every stated limit.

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
Rows                            every stated limit that is linear or convex in
                                the weights becomes a constraint row on the
                                program, not advice for a later stage. A limit
                                the solver cannot express — the top-five cap and
                                the trade count — is enforced by the discrete
                                stage, which owns the binary variables it needs;
                                enforcing it here as an approximation would be a
                                silent second reading of the same constraint.
==============================  =============================================
"""

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any

import numpy as np
from numpy.typing import NDArray

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraints import ParsedConstraint
from portfolio_rebalancer.feasibility import (
    binding_scalar,
    binding_values,
    cash_box,
    position_box,
)
from portfolio_rebalancer.models import (
    Asset,
    Diagnostic,
    ObjectiveType,
    Optimization,
    PipelineFailure,
    PipelineStatus,
    Solver,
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
        ObjectiveType.TARGET_RETURN,
    }
)
_NEEDS_EXPECTED_RETURNS = frozenset(
    {ObjectiveType.MAXIMIZE_SHARPE, ObjectiveType.TARGET_RETURN}
)
_NEEDS_BENCHMARK = frozenset({ObjectiveType.MINIMIZE_TRACKING_ERROR})

# Constraint types that need data the objective itself may not: a risk cap needs
# the covariance even when the objective is turnover, and a return floor needs
# the return series even when the objective is variance.
_COVARIANCE_CONSTRAINTS = frozenset({"MAX_VOLATILITY", "MAX_TRACKING_ERROR"})
_RETURN_CONSTRAINTS = frozenset({"MIN_EXPECTED_RETURN"})
_BENCHMARK_CONSTRAINTS = frozenset(
    {"MAX_SECTOR_ACTIVE_WEIGHT", "MAX_TRACKING_ERROR"}
)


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
    precision: float = 1e-12
    covariance: NDArray[np.float64] | None = None
    expected_returns: NDArray[np.float64] | None = None
    benchmark_weights: NDArray[np.float64] | None = None
    constraints: tuple[ParsedConstraint, ...] = ()
    betas: tuple[float, ...] = ()
    sectors: tuple[str, ...] = ()
    factor_scores: Mapping[str, tuple[float | None, ...]] = field(
        default_factory=dict
    )
    risk_free_rate: float = 0.0


def _cvxpy() -> Any:
    """Return cvxpy without letting its missing type information reach mypy.

    The library carries no stubs, so every attribute it exposes would otherwise
    be an untyped-attribute error here. Keeping the import in one helper means
    the package only pays the import cost when a solver is actually run.
    """

    import cvxpy

    return cvxpy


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


def _factor_matrix(
    assets: Sequence[Asset],
    tickers: Sequence[str],
) -> Mapping[str, tuple[float | None, ...]]:
    """Return the supplied factor scores in universe order, gaps preserved."""

    by_ticker = {asset.ticker: asset.factor_exposures for asset in assets}
    names = ("growth", "value", "momentum", "quality", "low_volatility", "size")
    return {
        name: tuple(
            None
            if by_ticker.get(ticker) is None
            else getattr(by_ticker[ticker], name)
            for ticker in tickers
        )
        for name in names
    }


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


def _in_order(
    validated: ValidatedInputs,
    tickers: Sequence[str],
) -> tuple[Asset, ...]:
    """Return the assets in universe order, which is the only order that matters."""

    by_ticker = {asset.ticker: asset for asset in validated.market_data.assets}
    return tuple(by_ticker[ticker] for ticker in tickers)


def build_problem(
    state: NormalizedState,
    validated: ValidatedInputs,
    constraints: Sequence[ParsedConstraint],
    objective: ObjectiveType,
) -> OptimizationProblem | PipelineFailure:
    """Assemble the continuous program, or the failure §4.0 owes the objective."""

    portfolio = state.portfolio
    tickers = portfolio.universe.tickers
    stated = {item.type for item in constraints}

    if objective is ObjectiveType.TARGET_RETURN and not (
        stated & _RETURN_CONSTRAINTS
    ):
        return _failure(
            ErrorCode.MISSING_EXPECTED_RETURN,
            "DATA_INSUFFICIENT",
            "user_objective: a target-return objective needs a stated "
            "MIN_EXPECTED_RETURN limit to target, and none was supplied",
            "structured_constraints",
        )

    covariance: NDArray[np.float64] | None = None
    if objective in _NEEDS_COVARIANCE or stated & _COVARIANCE_CONSTRAINTS:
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
    if objective in _NEEDS_EXPECTED_RETURNS or stated & _RETURN_CONSTRAINTS:
        resolved = _expected_returns(validated.market_data.assets, tickers)
        if isinstance(resolved, PipelineFailure):
            return resolved
        expected = resolved

    benchmark: NDArray[np.float64] | None = None
    if objective in _NEEDS_BENCHMARK or stated & _BENCHMARK_CONSTRAINTS:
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
        # The finest weight the response can report. A solver residual below
        # half of this cannot change any printed number, so it is noise; a
        # breach above it is material. Using the configured precision keeps the
        # dividing line a contract figure rather than a tuned constant.
        precision=10.0 ** -validated.calculation_config.rounding.weight_decimals,
        covariance=covariance,
        expected_returns=expected,
        benchmark_weights=benchmark,
        constraints=tuple(constraints),
        betas=tuple(
            asset.require_beta() for asset in _in_order(validated, tickers)
        ),
        sectors=tuple(portfolio.universe.sector_by_ticker[t] for t in tickers),
        factor_scores=_factor_matrix(validated.market_data.assets, tickers),
        risk_free_rate=validated.calculation_config.risk_free_rate_annual,
    )

    _assert_aligned(problem)
    missing_factor = _missing_factor(problem, tuple(constraints))
    if missing_factor is not None:
        return missing_factor
    failure = _check_budget(problem)
    if failure is not None:
        return failure
    return problem


def _missing_factor(
    problem: OptimizationProblem,
    constraints: tuple[ParsedConstraint, ...],
) -> PipelineFailure | None:
    """Refuse a factor limit that cannot be built into a row.

    A missing score used to drop the row silently, which turns a stated limit
    into no limit at all. §4.0 rule 3 asks for ``DATA_INSUFFICIENT`` instead:
    the constraint is unevaluable, so no proposal about it can be honest.
    """

    stated = {
        item.target
        for item in constraints
        if item.type
        in {
            "MIN_FACTOR_EXPOSURE",
            "MAX_FACTOR_EXPOSURE",
        }
    }
    for factor in sorted(name for name in stated if name is not None):
        scores = problem.factor_scores.get(factor)
        if scores is not None and all(value is not None for value in scores):
            continue
        return _failure(
            ErrorCode.MISSING_FACTOR_EXPOSURE,
            "DATA_INSUFFICIENT",
            "market_data.assets: a factor exposure limit on "
            f"{factor} needs that score for every universe asset, and at "
            "least one is absent",
            "assets",
        )
    return None


@dataclass(frozen=True)
class _Program:
    """The arrays every objective and row reads, with cash as the last entry."""

    expected: NDArray[np.float64]
    covariance: NDArray[np.float64]
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    current: NDArray[np.float64]
    benchmark: NDArray[np.float64] | None
    size: int


def _program(problem: OptimizationProblem) -> _Program:
    size = len(problem.tickers)
    expected = np.zeros(size + 1)
    if problem.expected_returns is not None:
        expected[:size] = problem.expected_returns
    covariance = np.zeros((size + 1, size + 1))
    if problem.covariance is not None:
        covariance[:size, :size] = problem.covariance
    lower = np.array([*problem.lower, problem.cash.floor], dtype=np.float64)
    upper = np.array([*problem.upper, problem.cash.cap], dtype=np.float64)
    current = np.array(
        [*problem.current_weights, problem.cash.current_weight], dtype=np.float64
    )
    benchmark = None
    if problem.benchmark_weights is not None:
        benchmark = np.zeros(size + 1)
        benchmark[:size] = problem.benchmark_weights
        # The benchmark carries an implicit cash leg: the universe reconciles
        # benchmark weights against a ceiling of one, so a benchmark that
        # invests 95% holds 5% cash by construction.
        benchmark[size] = 1.0 - float(problem.benchmark_weights.sum())
    return _Program(
        expected=expected,
        covariance=covariance,
        lower=lower,
        upper=upper,
        current=current,
        benchmark=benchmark,
        size=size,
    )


def _members(problem: OptimizationProblem, sector: str) -> list[int]:
    return [index for index, name in enumerate(problem.sectors) if name == sector]


def constraint_rows(
    problem: OptimizationProblem,
) -> list[Callable[[Any], Any]]:
    """Return every stated limit as one cvxpy constraint per limit.

    Each callable takes the solver's weight variable and returns the row, which
    is the shape PyPortfolioOpt's ``add_constraint`` expects and also the shape
    the direct cvxpy path needs. Building both from one list is the point: the
    two backends must never disagree about which limits are enforced.

    The top-five cap and the trade count are deliberately absent. Both need
    integer or auxiliary variables, both are enforced by the discrete stage, and
    approximating them here would be a second, quieter reading of the same
    constraint.
    """

    cp = _cvxpy()

    program = _program(problem)
    size = program.size
    stated = problem.constraints
    rows: list[Callable[[Any], Any]] = []

    def coefficient_row(
        coefficients: NDArray[np.float64],
    ) -> Callable[[Any], Any]:
        def build(w: object) -> object:
            return coefficients @ w  # type: ignore[operator]

        return build

    def sum_row(
        indices: list[int],
        offset: float,
    ) -> Callable[[Any], Any]:
        def build(w: object) -> object:
            return cp.sum(w[indices]) - offset  # type: ignore[index]

        return build

    for sector, (limit, _) in sorted(
        binding_values(stated, "MAX_SECTOR_WEIGHT", tightest="min").items()
    ):
        indices = _members(problem, sector)
        if indices:
            rows.append(_upper(sum_row(indices, 0.0), float(limit)))
    for sector, (limit, _) in sorted(
        binding_values(stated, "MIN_SECTOR_WEIGHT", tightest="max").items()
    ):
        indices = _members(problem, sector)
        if indices:
            rows.append(_lower(sum_row(indices, 0.0), float(limit)))
    for sector, (limit, _) in sorted(
        binding_values(stated, "MAX_SECTOR_ACTIVE_WEIGHT", tightest="min").items()
    ):
        indices = _members(problem, sector)
        if not indices or program.benchmark is None:
            continue
        base = float(program.benchmark[indices].sum())
        rows.append(_upper(sum_row(indices, base), float(limit)))
        rows.append(_lower(sum_row(indices, base), -float(limit)))

    beta = np.zeros(size + 1)
    beta[:size] = problem.betas
    minimum_beta = binding_scalar(stated, "MIN_BETA", tightest="max")
    if minimum_beta is not None:
        rows.append(_lower(coefficient_row(beta), float(minimum_beta[0])))
    maximum_beta = binding_scalar(stated, "MAX_BETA", tightest="min")
    if maximum_beta is not None:
        rows.append(_upper(coefficient_row(beta), float(maximum_beta[0])))

    for factor, (limit, _) in sorted(
        binding_values(stated, "MIN_FACTOR_EXPOSURE", tightest="max").items()
    ):
        row = _factor_row(problem, factor)
        if row is not None:
            rows.append(_lower(row, float(limit)))
    for factor, (limit, _) in sorted(
        binding_values(stated, "MAX_FACTOR_EXPOSURE", tightest="min").items()
    ):
        row = _factor_row(problem, factor)
        if row is not None:
            rows.append(_upper(row, float(limit)))

    minimum_return = binding_scalar(stated, "MIN_EXPECTED_RETURN", tightest="max")
    if minimum_return is not None:
        rows.append(
            _lower(coefficient_row(program.expected), float(minimum_return[0]))
        )

    volatility = binding_scalar(stated, "MAX_VOLATILITY", tightest="min")
    if volatility is not None:
        rows.append(_quadratic_cap(program.covariance, float(volatility[0]) ** 2))
    tracking = binding_scalar(stated, "MAX_TRACKING_ERROR", tightest="min")
    if tracking is not None and program.benchmark is not None:
        rows.append(
            _quadratic_cap(
                program.covariance,
                float(tracking[0]) ** 2,
                shift=program.benchmark,
            )
        )
    turnover = binding_scalar(stated, "MAX_TURNOVER", tightest="min")
    if turnover is not None:
        rows.append(_turnover_cap(program.current, 2.0 * float(turnover[0])))

    return rows


def _upper(
    expression: Callable[[Any], Any],
    limit: float,
) -> Callable[[Any], Any]:
    def build(w: object) -> object:
        return expression(w) <= limit

    return build


def _lower(
    expression: Callable[[Any], Any],
    limit: float,
) -> Callable[[Any], Any]:
    def build(w: object) -> object:
        return expression(w) >= limit

    return build


def _quadratic_cap(
    covariance: NDArray[np.float64],
    squared_limit: float,
    shift: NDArray[np.float64] | None = None,
) -> Callable[[Any], Any]:
    """Return ``(w - shift)' * covariance * (w - shift) <= limit^2``.

    The variance, not the standard deviation, is what a convex solver can hold:
    the two forms are the same statement, and squaring the limit is exact.
    """

    cp = _cvxpy()

    def build(w: object) -> object:
        target = w if shift is None else w - shift  # type: ignore[operator]
        return cp.quad_form(target, cp.psd_wrap(covariance)) <= squared_limit

    return build


def _turnover_cap(
    current: NDArray[np.float64],
    limit: float,
) -> Callable[[Any], Any]:
    """Return the one-way turnover row: ``sum(|w - w0|) <= 2 * limit``.

    One-way turnover is half the L1 distance, so the doubled limit is the same
    statement. Cash participates: moving into cash is a trade like any other.
    """

    cp = _cvxpy()

    def build(w: object) -> object:
        return cp.sum(cp.abs(w - current)) <= limit  # type: ignore[operator]

    return build


def _factor_row(
    problem: OptimizationProblem,
    factor: str,
) -> Callable[[Any], Any] | None:
    """Return the factor-exposure row, or ``None`` when a score is missing."""

    scores = problem.factor_scores.get(factor)
    if scores is None or any(value is None for value in scores):
        return None
    coefficients = np.zeros(len(problem.tickers) + 1)
    coefficients[: len(problem.tickers)] = [
        float(value) for value in scores if value is not None
    ]

    def build(w: object) -> object:
        return coefficients @ w  # type: ignore[operator]

    return build


# The iteration-limit keyword each solver accepts, measured against cvxpy 1.9.3:
# CLARABEL and OSQP take ``max_iter``, SCS takes ``max_iters``, and HIGHS and
# SCIPY have no such option at all. Guessing one produces a solver error at the
# wrong layer, so a request that sets a limit for a solver without one is
# refused before anything is built.
_ITERATION_LIMIT_OPTION: Mapping[Solver, str | None] = {
    Solver.CLARABEL: "max_iter",
    Solver.OSQP: "max_iter",
    Solver.SCS: "max_iters",
    Solver.HIGHS: None,
    Solver.SCIPY: None,
}


@dataclass(frozen=True)
class ContinuousSolution:
    """Target weights in universe order, and the cash leg they leave behind."""

    objective: ObjectiveType
    tickers: tuple[str, ...]
    weights: NDArray[np.float64]
    cash_weight: float
    solver: str
    method: str


def _solver_failure(message: str) -> PipelineFailure:
    """Return §4.0 rule 5: the data was complete, the solver gave no answer."""

    return _failure(
        ErrorCode.OPTIMIZATION_FAILED,
        "OPTIMIZATION_FAILED",
        message,
        None,
    )


# Solver statuses that are a proof rather than a failure: the solver explored the
# feasible set and found it empty. §4.0 rule 2 outranks rule 5 for those, because
# the limits themselves are in conflict and the caller is owed a way forward.
_INFEASIBLE_STATUSES = frozenset({"infeasible", "infeasible_inaccurate"})


def _infeasible(message: str) -> PipelineFailure:
    """Return §4.0 rule 2: the stated limits cannot all hold."""

    return _failure(
        ErrorCode.CONSTRAINTS_INFEASIBLE,
        "INFEASIBLE",
        message,
        "structured_constraints",
    )


def _options(config: Optimization) -> dict[str, object]:
    option = _ITERATION_LIMIT_OPTION[config.solver]
    if config.max_iterations is None or option is None:
        return {}
    return {option: config.max_iterations}


def _check_weights(
    problem: OptimizationProblem,
    weights: NDArray[np.float64],
    config: Optimization,
    method: str,
) -> ContinuousSolution | PipelineFailure:
    size = len(problem.tickers)
    if weights.shape != (size + 1,):
        return _solver_failure(
            f"the solver returned {weights.size} weights for {size} assets "
            "and one cash leg"
        )
    return ContinuousSolution(
        objective=problem.objective,
        tickers=problem.tickers,
        weights=weights[:size],
        cash_weight=float(weights[size]),
        solver=str(config.solver),
        method=method,
    )


def _pypfopt_solution(
    problem: OptimizationProblem,
    config: Optimization,
) -> ContinuousSolution | PipelineFailure:
    """Solve the two objectives PyPortfolioOpt expresses directly.

    ``min_volatility`` and ``efficient_return`` minimise the variance subject to
    the rows this module supplies, with no variable transformation, so every row
    reaches the solver exactly as stated.
    """

    from pypfopt import EfficientFrontier  # type: ignore[import-untyped]

    program = _program(problem)
    bounds = list(zip(program.lower, program.upper, strict=True))
    try:
        frontier = EfficientFrontier(
            program.expected,
            program.covariance,
            weight_bounds=bounds,
            solver=str(config.solver),
            solver_options=_options(config),
        )
        for row in constraint_rows(problem):
            frontier.add_constraint(row)
        if problem.objective is ObjectiveType.TARGET_RETURN:
            target = binding_scalar(
                problem.constraints, "MIN_EXPECTED_RETURN", tightest="max"
            )
            assert target is not None
            frontier.efficient_return(target_return=float(target[0]))
            method = "efficient_return"
        else:
            frontier.min_volatility()
            method = "min_volatility"
        weights = np.asarray(frontier.weights, dtype=np.float64)
    except Exception as error:
        # One boundary, several error types: pypfopt raises OptimizationError or
        # InstantiationError, cvxpy raises SolverError, numpy raises ValueError,
        # and which one depends on the solver. §4.0 rule 5 makes them one status,
        # so a narrower clause here would let a real failure escape the contract.
        # The one distinction worth making is whether the solver said the set is
        # empty: pypfopt re-raises cvxpy's status inside its message, so the word
        # is the only evidence available at this boundary, and it is checked
        # rather than passed on.
        if "infeasible" in str(error).lower():
            return _infeasible(
                f"the {config.solver} solver proved that no portfolio satisfies "
                "every stated limit"
            )
        return _solver_failure(
            f"the {config.solver} solver reported {type(error).__name__}; "
            "no weights were produced"
        )
    return _check_weights(problem, weights, config, method)


def _tangency(
    problem: OptimizationProblem,
    config: Optimization,
) -> ContinuousSolution | PipelineFailure:
    """Maximise the Sharpe ratio over the box and the rows.

    The ratio is quasiconcave, not concave, so it is not written as an objective.
    Instead the program answers a feasibility question — "is there a portfolio
    whose excess return is at least ``t`` times its standard deviation?" — which
    is a second-order cone and therefore convex. Bisection on ``t`` finds the
    largest feasible ratio, and at that ratio the program maximises excess return
    so the answer is a single vertex rather than an arbitrary feasible point.

    This path exists because PyPortfolioOpt's max-Sharpe transform rescales the
    weight variable by a factor, which is exact for a homogeneous row such as a
    sector cap and wrong for a row with a constant term such as an active-weight
    cap, a turnover limit, or a variance cap. Solving it here keeps every row
    meaning what it says.
    """

    cp = _cvxpy()

    program = _program(problem)
    size = program.size
    excess = program.expected - problem.risk_free_rate
    # Any matrix L with L'L = covariance is enough for the cone; the square root
    # is taken through the eigenvalues so a singular covariance (the cash leg is
    # a zero row) is not an error.
    eigenvalues, vectors = np.linalg.eigh(program.covariance)
    root = np.diag(np.sqrt(np.clip(eigenvalues, 0.0, None))) @ vectors.T

    rows = constraint_rows(problem)
    w = cp.Variable(size + 1)

    def feasible(ratio: float) -> tuple[str, NDArray[np.float64] | None]:
        constraints = [
            cp.sum(w) == 1,
            w >= program.lower,
            w <= program.upper,
            *(row(w) for row in rows),
            cp.SOC(excess @ w, ratio * (root @ w)),
        ]
        attempt = cp.Problem(cp.Maximize(excess @ w), constraints)
        try:
            with warnings.catch_warnings():
                # At the tangent the cone is nearly degenerate, and cvxpy warns
                # that the answer may be inaccurate. The status below is what
                # decides whether the answer is used, so the warning is noise
                # that would otherwise reach a caller's stderr on every run.
                warnings.simplefilter("ignore")
                attempt.solve(solver=str(config.solver), **_options(config))
        except Exception:
            # Near the maximum the cone is tangent to the box and the solver
            # reports a numerical failure instead of "infeasible". Both mean the
            # same thing for a bracketing step — this ratio was not attained —
            # and the bisection then narrows from below, so a failure at the
            # boundary costs precision, never correctness.
            return "failed", None
        value = None if w.value is None else np.asarray(w.value, dtype=np.float64)
        return str(attempt.status), value

    status, weights = feasible(0.0)
    if status not in ("optimal", "optimal_inaccurate") or weights is None:
        return _solver_failure(
            "the Sharpe search found no admissible portfolio with a positive "
            "excess return: either none beats the "
            f"{problem.risk_free_rate} risk-free rate, or the configured solver "
            "could not solve the second-order cone this objective needs"
        )

    high = 1.0
    for _ in range(40):
        status, _ = feasible(high)
        if status in ("optimal", "optimal_inaccurate"):
            high *= 2.0
            continue
        break
    else:
        return _solver_failure("the Sharpe ratio search did not bracket a maximum")

    low = 0.0
    best = weights
    for _ in range(60):
        middle = 0.5 * (low + high)
        status, candidate = feasible(middle)
        if status in ("optimal", "optimal_inaccurate") and candidate is not None:
            low = middle
            best = candidate
        else:
            high = middle
        if high - low <= 1e-9 * max(1.0, high):
            break

    return _check_weights(problem, best, config, "max_sharpe")


def _direct_solve(
    problem: OptimizationProblem,
    config: Optimization,
) -> ContinuousSolution | PipelineFailure:
    """Solve the objectives PyPortfolioOpt does not express directly.

    Tracking error and turnover are objectives over a weight *difference*, and
    neither is a variance minimisation of the weight vector, so both are written
    here with the same row list the other path uses.
    """

    cp = _cvxpy()

    program = _program(problem)
    size = program.size
    w = cp.Variable(size + 1)
    rows = constraint_rows(problem)
    constraints = [
        cp.sum(w) == 1,
        w >= program.lower,
        w <= program.upper,
        *(row(w) for row in rows),
    ]

    if problem.objective is ObjectiveType.MINIMIZE_TRACKING_ERROR:
        if program.benchmark is None:
            return _solver_failure(
                "a tracking-error objective needs benchmark weights, and none "
                "reached the solver"
            )
        difference = w - program.benchmark
        objective = cp.quad_form(difference, cp.psd_wrap(program.covariance))
        method = "tracking_error"
    elif problem.objective is ObjectiveType.MINIMIZE_TURNOVER:
        objective = cp.sum(cp.abs(w - program.current))
        method = "turnover"
    else:
        return _solver_failure(
            f"the {problem.objective} objective has no solver path"
        )

    attempt = cp.Problem(cp.Minimize(objective), constraints)
    try:
        attempt.solve(solver=str(config.solver), **_options(config))
    except Exception as error:
        if "infeasible" in str(error).lower():
            return _infeasible(
                f"the {config.solver} solver proved that no portfolio satisfies "
                "every stated limit"
            )
        return _solver_failure(
            f"the {config.solver} solver reported {type(error).__name__}; "
            "no weights were produced"
        )
    if w.value is None or attempt.status not in ("optimal", "optimal_inaccurate"):
        if attempt.status in _INFEASIBLE_STATUSES:
            return _infeasible(
                f"the {config.solver} solver proved that no portfolio satisfies "
                "every stated limit"
            )
        return _solver_failure(
            f"the {config.solver} solver reported {attempt.status}; no weights "
            "were produced"
        )
    return _check_weights(
        problem, np.asarray(w.value, dtype=np.float64), config, method
    )


def solve(
    problem: OptimizationProblem,
    config: Optimization,
) -> ContinuousSolution | PipelineFailure:
    """Solve the continuous program: the one entry point that touches a solver.

    Every library type stays inside these functions, so replacing the backend is
    a change here and nowhere else. A solver that raises, refuses the problem, or
    cannot take the configured iteration limit comes back as
    ``OPTIMIZATION_FAILED``, never as a partly solved weight vector.
    """

    limit_option = _ITERATION_LIMIT_OPTION[config.solver]
    if config.max_iterations is not None and limit_option is None:
        return _solver_failure(
            f"the {config.solver} solver accepts no iteration limit, so "
            "max_iterations cannot be honoured; use CLARABEL, OSQP, or SCS"
        )

    if problem.objective in (
        ObjectiveType.MINIMIZE_VOLATILITY,
        ObjectiveType.TARGET_RETURN,
    ):
        return _pypfopt_solution(problem, config)
    if problem.objective is ObjectiveType.MAXIMIZE_SHARPE:
        return _tangency(problem, config)
    return _direct_solve(problem, config)


def _invalid(message: str) -> PipelineFailure:
    """Return §4.0 rule 6: the solver answered, but not with a usable point."""

    return _failure(
        ErrorCode.SOLVER_RESULT_INVALID,
        "NUMERICAL_ERROR",
        message,
        None,
    )


def validate_solution(
    solution: ContinuousSolution,
    problem: OptimizationProblem,
) -> ContinuousSolution | PipelineFailure:
    """Refuse a solver answer the contract cannot use (P3.1c).

    Three shapes are checked: every weight is finite, every weight is inside the
    box, and the weights plus cash still hold the budget. The tolerance is the
    configured ``weight_sum`` one, the same figure §5.1 uses, because a solver
    that returns a cash leg of -3e-13 against a floor of zero is reporting
    residual noise rather than a breach. Rejecting that noise would reject every
    honest answer; accepting a material breach would ship an impossible one.

    Within the tolerance the point is *clamped*, so the allocation stage never
    sees a weight outside its own bounds. Cash is then recomputed from the
    clamped weights and compared with the solver's own cash value, which is what
    keeps the two from disagreeing silently.

    The identity is therefore exact up to the same residual, not absolutely: a
    cash value snapped from -4.6e-8 to 0 moves the sum by that much, and the band
    is `max(weight_sum, half the reporting precision)` on purpose, because a
    residual below half of the last printed digit cannot change any number the
    response carries. Only a breach wider than that is reported.
    """

    size = len(problem.tickers)
    weights = np.asarray(solution.weights, dtype=np.float64)
    if weights.shape != (size,):
        return _invalid(
            f"the solution carries {weights.size} weights for {size} assets"
        )
    if not np.all(np.isfinite(weights)) or not math.isfinite(solution.cash_weight):
        return _invalid("the solution contains a non-finite weight")

    residual = max(problem.tolerance, 0.5 * problem.precision)
    overshoot = float(
        max(np.max(weights - problem.upper), np.max(problem.lower - weights))
    )
    if overshoot > residual:
        return _invalid(
            "the solution leaves its position bounds by "
            f"{overshoot:.3g}, more than the {residual:.3g} a solver residual "
            "may explain"
        )

    clamped = np.clip(weights, problem.lower, problem.upper)
    cash = 1.0 - float(clamped.sum())
    if abs(cash - solution.cash_weight) > residual:
        return _invalid(
            "the weights and the cash leg do not sum to 1 within the "
            f"{residual:.3g} a solver residual may explain"
        )
    if cash < problem.cash.floor - residual or cash > problem.cash.cap + residual:
        return _invalid(
            f"the cash leg is {cash:.6g}, outside [{problem.cash.floor}, "
            f"{problem.cash.cap}]"
        )
    # A cash leg inside the residual but outside its bounds is snapped to the
    # nearest admissible value. The allocation then reads the *portfolio's*
    # cash, not this weight, so the snap cannot move a trade; it only keeps an
    # impossible-looking number from being carried forward.
    cash = min(max(cash, problem.cash.floor), problem.cash.cap)
    return replace(solution, weights=clamped, cash_weight=cash)
