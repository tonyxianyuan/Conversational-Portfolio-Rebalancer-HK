"""The solver adapter: one entry point, and a typed failure when it fails."""

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraints import ParsedConstraint
from portfolio_rebalancer.models import (
    ConstraintUnit,
    ObjectiveType,
    Optimization,
    PipelineFailure,
    Solver,
)
from portfolio_rebalancer.normalization import NormalizedState, normalize
from portfolio_rebalancer.optimization import (
    ContinuousSolution,
    OptimizationProblem,
    build_problem,
    solve,
)
from portfolio_rebalancer.validation import ValidatedInputs, validate_inputs

ROOT = Path(__file__).resolve().parents[2]
VALID_DIR = ROOT / "examples" / "valid_minimal"
NOW = datetime(2026, 11, 27, 21, 0, tzinfo=UTC)

# Two assets keep the minimum-variance solution hand-checkable:
#   w_AAA = (var_BBB - rho*vol_AAA*vol_BBB) / (var_AAA + var_BBB
#                                              - 2*rho*vol_AAA*vol_BBB)
#         = (0.0256 - 0.0088) / (0.0484 + 0.0256 - 0.0176) = 0.0168 / 0.0564
MINIMUM_VARIANCE_AAA = 0.0168 / 0.0564
MINIMUM_VARIANCE_BBB = 1 - MINIMUM_VARIANCE_AAA


def document(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((VALID_DIR / name).read_text(encoding="utf-8"))
    return loaded


def _two_asset_documents() -> tuple[dict[str, Any], dict[str, Any]]:
    """Trim the fixture to AAA and BBB so the answer can be checked by hand."""

    market = document("market_data.json")
    market["assets"] = [
        asset for asset in market["assets"] if asset["ticker"] in {"AAA", "BBB"}
    ]
    market["correlation_matrix_90d"] = {
        "tickers": ["AAA", "BBB"],
        "values": [[1.0, 0.25], [0.25, 1.0]],
    }
    for row in market["return_series"]["rows"]:
        row["returns"] = {
            ticker: value
            for ticker, value in row["returns"].items()
            if ticker in {"AAA", "BBB"}
        }

    portfolio = document("portfolio_state.json")
    portfolio["positions"] = [
        position
        for position in portfolio["positions"]
        if position["ticker"] in {"AAA", "BBB"}
    ]
    portfolio["benchmark"] = {
        "name": "SYNTHETIC_TWO",
        "weights": {"AAA": 0.40, "BBB": 0.35},
        "sector_exposures": {"Technology": 0.40, "Health Care": 0.35},
    }
    return portfolio, market


def _normalized(
    portfolio: dict[str, Any] | None = None,
    market: dict[str, Any] | None = None,
) -> tuple[NormalizedState, ValidatedInputs]:
    trimmed_portfolio, trimmed_market = _two_asset_documents()
    validated = validate_inputs(
        portfolio or trimmed_portfolio,
        market or trimmed_market,
        document("user_objective.json"),
        document("calculation_config.json"),
    )
    assert isinstance(validated, ValidatedInputs), validated
    state = normalize(validated, now=NOW)
    assert isinstance(state, NormalizedState), state
    return state, validated


def _sector(
    identifier: str,
    constraint_type: str,
    target: str,
    value: str,
) -> ParsedConstraint:
    return ParsedConstraint(
        id=identifier,
        type=constraint_type,  # type: ignore[arg-type]
        target=target,
        value=Decimal(value),
        unit=ConstraintUnit.DECIMAL,
        source_text="test clause",
    )


def _constraint(
    identifier: str,
    constraint_type: str,
    value: str,
) -> ParsedConstraint:
    return ParsedConstraint(
        id=identifier,
        type=constraint_type,  # type: ignore[arg-type]
        target=None,
        value=Decimal(value),
        unit=ConstraintUnit.DECIMAL,
        source_text="test clause",
    )


def _problem(
    objective: ObjectiveType = ObjectiveType.MINIMIZE_VOLATILITY,
    constraints: list[ParsedConstraint] | None = None,
) -> OptimizationProblem:
    state, validated = _normalized()
    outcome = build_problem(state, validated, constraints or [], objective)
    assert isinstance(outcome, OptimizationProblem), outcome
    return outcome


def _config(
    solver: Solver = Solver.CLARABEL,
    max_iterations: int | None = None,
) -> Optimization:
    return Optimization(solver=solver, max_iterations=max_iterations)


def _solution(
    problem: OptimizationProblem,
    config: Optimization,
) -> ContinuousSolution:
    outcome = solve(problem, config)
    assert isinstance(outcome, ContinuousSolution), outcome
    return outcome


def _failure(problem: OptimizationProblem, config: Optimization) -> PipelineFailure:
    outcome = solve(problem, config)
    assert isinstance(outcome, PipelineFailure), outcome
    return outcome


def test_minimum_variance_matches_the_closed_form() -> None:
    constraints = [_constraint("C1", "MAX_CASH_WEIGHT", "0")]
    solution = _solution(_problem(constraints=constraints), _config())

    assert solution.tickers == ("AAA", "BBB")
    assert solution.weights[0] == pytest.approx(MINIMUM_VARIANCE_AAA, abs=1e-6)
    assert solution.weights[1] == pytest.approx(MINIMUM_VARIANCE_BBB, abs=1e-6)
    assert solution.cash_weight == pytest.approx(0.0, abs=1e-9)
    assert solution.method == "min_volatility"


def test_the_cash_cap_is_where_minimum_variance_stops() -> None:
    """Cash has no variance, so an unbounded cash leg wins outright."""

    constraints = [_constraint("C1", "MAX_CASH_WEIGHT", "0.30")]
    solution = _solution(_problem(constraints=constraints), _config())

    assert solution.cash_weight == pytest.approx(0.30, abs=1e-6)
    assert solution.weights[0] == pytest.approx(0.7 * MINIMUM_VARIANCE_AAA, abs=1e-6)
    assert solution.weights[1] == pytest.approx(0.7 * MINIMUM_VARIANCE_BBB, abs=1e-6)


def test_the_solution_sums_to_one_with_its_cash_leg() -> None:
    constraints = [_constraint("C1", "MAX_CASH_WEIGHT", "0.30")]
    solution = _solution(_problem(constraints=constraints), _config())

    total = float(solution.weights.sum()) + solution.cash_weight
    assert total == pytest.approx(1.0, abs=1e-6)


def test_a_solver_that_cannot_take_a_quadratic_program_fails_typed() -> None:
    failure = _failure(_problem(), _config(solver=Solver.SCIPY))

    assert failure.status == "OPTIMIZATION_FAILED"
    assert failure.diagnostics[0].code is ErrorCode.OPTIMIZATION_FAILED
    assert "SCIPY" in failure.diagnostics[0].message


def test_an_iteration_limit_the_solver_has_no_option_for_is_refused() -> None:
    failure = _failure(_problem(), _config(solver=Solver.HIGHS, max_iterations=10))

    assert failure.status == "OPTIMIZATION_FAILED"
    assert "max_iterations" in failure.diagnostics[0].message


def _targeted(
    constraint_type: str,
    value: str,
    target: str | None = None,
) -> ParsedConstraint:
    return ParsedConstraint(
        id="C1",
        type=constraint_type,  # type: ignore[arg-type]
        target=target,
        value=Decimal(value),
        unit=ConstraintUnit.DECIMAL,
        source_text="test clause",
    )


def test_maximum_sharpe_is_the_tangency_portfolio() -> None:
    """Closed form: w = Sigma^-1 (mu - rf) / 1' Sigma^-1 (mu - rf).

    With AAA at 9% and 22% volatility, BBB at 6% and 16%, a 3% risk-free rate,
    and a correlation of 0.25, the excess-return vector is (0.06, 0.03) and
    Sigma = [[0.0484, 0.0088], [0.0088, 0.0256]]. Reading in the fixture order
    (AAA, BBB) gives 0.57924 / 0.42076.
    """

    solution = _solution(
        _problem(objective=ObjectiveType.MAXIMIZE_SHARPE),
        _config(),
    )

    assert solution.method == "max_sharpe"
    assert solution.weights[0] == pytest.approx(0.57924, abs=1e-4)
    assert solution.weights[1] == pytest.approx(0.42076, abs=1e-4)
    assert solution.cash_weight == pytest.approx(0.0, abs=1e-6)


def test_maximum_sharpe_leaves_cash_when_nothing_beats_the_risk_free_rate() -> None:
    """Cash earns nothing, so a 3% risk-free rate makes it a dominated asset."""

    solution = _solution(
        _problem(objective=ObjectiveType.MAXIMIZE_SHARPE),
        _config(),
    )

    assert solution.cash_weight < 1e-7


def test_target_return_minimises_volatility_at_the_target() -> None:
    """A 6% target sits above the minimum-variance return of 6.89%? No.

    The minimum-variance mix already returns 6.89%, so the target binds only
    because cash is admissible: cash lowers variance and the floor has to be met
    exactly, which the solver does at 0.3719 / 0.4422 / 0.1859.
    """

    solution = _solution(
        _problem(
            objective=ObjectiveType.TARGET_RETURN,
            constraints=[_targeted("MIN_EXPECTED_RETURN", "0.06")],
        ),
        _config(),
    )

    achieved = 0.09 * solution.weights[0] + 0.06 * solution.weights[1]
    assert solution.method == "efficient_return"
    assert achieved == pytest.approx(0.06, abs=1e-6)
    assert solution.cash_weight > 0.0
    assert solution.weights[0] == pytest.approx(0.3719, abs=1e-3)


def test_a_target_return_without_a_stated_target_is_data_insufficient() -> None:
    state, validated = _normalized()
    outcome = build_problem(
        state, validated, [], ObjectiveType.TARGET_RETURN
    )

    assert isinstance(outcome, PipelineFailure)
    assert outcome.status == "DATA_INSUFFICIENT"
    assert outcome.diagnostics[0].code is ErrorCode.MISSING_EXPECTED_RETURN


def test_a_solver_proof_of_infeasibility_is_not_a_solver_failure() -> None:
    """§4.0 rule 2 outranks rule 5: an empty feasible set is a verdict.

    The minimum-variance portfolio is 14.35% volatile once cash is pinned at
    zero, so a 13% cap cannot hold. The analytic checks cannot see this
    combination, so the status has to come from the solver — and it has to be
    INFEASIBLE, because the caller is owed an explanation and a way forward
    rather than "the solver failed".
    """

    failure = _failure(
        _problem(
            constraints=[
                _constraint("C1", "MAX_CASH_WEIGHT", "0"),
                _constraint("C2", "MAX_VOLATILITY", "0.13"),
            ]
        ),
        _config(),
    )

    assert failure.status == "INFEASIBLE"
    assert failure.diagnostics[0].code is ErrorCode.CONSTRAINTS_INFEASIBLE


def test_minimum_tracking_error_matches_the_benchmark() -> None:
    """The benchmark is feasible inside the box, so distance zero is attainable."""

    solution = _solution(
        _problem(objective=ObjectiveType.MINIMIZE_TRACKING_ERROR),
        _config(),
    )

    assert solution.method == "tracking_error"
    assert solution.weights[0] == pytest.approx(0.40, abs=1e-6)
    assert solution.weights[1] == pytest.approx(0.35, abs=1e-6)
    # The benchmark invests 0.75, so it carries 0.25 cash by construction.
    assert solution.cash_weight == pytest.approx(0.25, abs=1e-6)


def test_a_tracking_error_cap_reaches_the_solver_as_a_row() -> None:
    """A cap needs the benchmark even when the objective does not.

    Cash is capped at 10%, so the unconstrained volatility answer sits 4.7%
    away from the 40/35 benchmark and a 3% tracking-error cap has to bind. The
    covariance is the fixture's: variances 0.0484 and 0.0256, covariance
    0.25 * 0.22 * 0.16 = 0.0088.
    """

    constraints = [
        _constraint("C1", "MAX_CASH_WEIGHT", "0.10"),
        _constraint("C2", "MAX_TRACKING_ERROR", "0.03"),
    ]
    solution = _solution(_problem(constraints=constraints), _config())

    first = solution.weights[0] - 0.40
    second = solution.weights[1] - 0.35
    variance = (
        0.0484 * first * first + 2 * 0.0088 * first * second + 0.0256 * second * second
    )
    assert variance**0.5 == pytest.approx(0.03, abs=1e-5)
    assert solution.cash_weight == pytest.approx(0.10, abs=1e-6)


def test_minimum_turnover_moves_only_what_a_limit_forces() -> None:
    """AAA must fall from 0.12 to 0.05; the rest of the book is left alone."""

    solution = _solution(
        _problem(
            objective=ObjectiveType.MINIMIZE_TURNOVER,
            constraints=[
                _targeted("MAX_POSITION_WEIGHT", "0.05", target="AAA"),
                _targeted("MIN_CASH_WEIGHT", "0.08"),
                _targeted("MAX_CASH_WEIGHT", "0.08"),
            ],
        ),
        _config(),
    )

    assert solution.method == "turnover"
    assert solution.weights[0] == pytest.approx(0.05, abs=1e-6)
    assert solution.weights[1] == pytest.approx(0.87, abs=1e-6)
    assert solution.cash_weight == pytest.approx(0.08, abs=1e-6)


def test_a_sector_cap_reaches_the_solver_as_a_row() -> None:
    """Technology holds only AAA, so the cap is a direct bound on its weight."""

    solution = _solution(
        _problem(
            constraints=[
                _sector("C1", "MAX_SECTOR_WEIGHT", "Technology", "0.06"),
                _targeted("MAX_CASH_WEIGHT", "0.30"),
            ]
        ),
        _config(),
    )

    assert solution.weights[0] == pytest.approx(0.06, abs=1e-6)


def test_a_beta_cap_reaches_the_solver_as_a_row() -> None:
    """Beta 0.5 needs cash: BBB alone still carries 0.80, so the cap binds."""

    solution = _solution(
        _problem(
            constraints=[
                _targeted("MAX_BETA", "0.5"),
                _targeted("MAX_CASH_WEIGHT", "0.40"),
            ]
        ),
        _config(),
    )

    beta = 1.10 * solution.weights[0] + 0.80 * solution.weights[1]
    assert beta == pytest.approx(0.5, abs=1e-6)
