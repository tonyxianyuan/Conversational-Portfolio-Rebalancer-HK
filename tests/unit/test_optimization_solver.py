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


def test_an_unwired_objective_fails_closed() -> None:
    """P3.1d wires the other four; until then they must not borrow min-variance."""

    failure = _failure(
        _problem(objective=ObjectiveType.MAXIMIZE_SHARPE),
        _config(),
    )

    assert failure.status == "OPTIMIZATION_FAILED"
    assert "MAXIMIZE_SHARPE" in failure.diagnostics[0].message
