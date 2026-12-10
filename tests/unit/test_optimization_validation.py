"""P3.1c: a solver answer must be finite, in-bounds, and hold the budget.

The distinction these tests pin down is the one P3.1b left open: cvxpy returned
a cash leg of ``-3e-13`` against a floor of zero, which is residual noise, while
a weight a basis point above its cap is a material breach. Both are "outside the
bounds", and only one of them may be rejected.
"""

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraints import ParsedConstraint
from portfolio_rebalancer.models import (
    ConstraintUnit,
    ObjectiveType,
    PipelineFailure,
)
from portfolio_rebalancer.normalization import NormalizedState, normalize
from portfolio_rebalancer.optimization import (
    ContinuousSolution,
    OptimizationProblem,
    build_problem,
    validate_solution,
)
from portfolio_rebalancer.validation import ValidatedInputs, validate_inputs

ROOT = Path(__file__).resolve().parents[2]
VALID_DIR = ROOT / "examples" / "valid_minimal"
NOW = datetime(2026, 11, 27, 21, 0, tzinfo=UTC)


def _document(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((VALID_DIR / name).read_text(encoding="utf-8"))
    return loaded


def _two_asset_problem(
    constraints: list[ParsedConstraint],
) -> OptimizationProblem:
    market = _document("market_data.json")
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
    portfolio = _document("portfolio_state.json")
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

    validated = validate_inputs(
        portfolio,
        market,
        _document("user_objective.json"),
        _document("calculation_config.json"),
    )
    assert isinstance(validated, ValidatedInputs), validated
    state = normalize(validated, now=NOW)
    assert isinstance(state, NormalizedState), state
    outcome = build_problem(
        state,
        validated,
        constraints,
        ObjectiveType.MINIMIZE_VOLATILITY,
    )
    assert isinstance(outcome, OptimizationProblem), outcome
    return outcome


def _constraint(
    identifier: str,
    constraint_type: str,
    value: str,
    target: str | None = None,
) -> ParsedConstraint:
    return ParsedConstraint(
        id=identifier,
        type=constraint_type,  # type: ignore[arg-type]
        target=target,
        value=Decimal(value),
        unit=ConstraintUnit.DECIMAL,
        source_text="test clause",
    )


def _capped() -> OptimizationProblem:
    """A problem with a 10% cap on AAA, so the box has a real upper bound."""

    return _two_asset_problem(
        [_constraint("C1", "MAX_POSITION_WEIGHT", "0.10", target="AAA")]
    )


def _solution(
    problem: OptimizationProblem,
    weights: list[float],
    cash_weight: float,
) -> ContinuousSolution:
    return ContinuousSolution(
        objective=problem.objective,
        tickers=problem.tickers,
        weights=np.array(weights, dtype=np.float64),
        cash_weight=cash_weight,
        solver="CLARABEL",
        method="min_volatility",
    )


def _failure(
    problem: OptimizationProblem,
    solution: ContinuousSolution,
) -> PipelineFailure:
    outcome = validate_solution(solution, problem)
    assert isinstance(outcome, PipelineFailure), outcome
    return outcome


def test_an_honest_solution_passes_unchanged() -> None:
    problem = _capped()
    solution = _solution(problem, [0.10, 0.60], 0.30)

    outcome = validate_solution(solution, problem)

    assert isinstance(outcome, ContinuousSolution)
    assert outcome.weights == pytest.approx([0.10, 0.60])
    assert outcome.cash_weight == pytest.approx(0.30)


def test_residual_noise_at_a_bound_is_clamped_not_rejected() -> None:
    problem = _capped()
    solution = _solution(problem, [0.10 + 1e-14, 0.60], 1 - 0.10 - 0.60 - 1e-14)

    outcome = validate_solution(solution, problem)

    assert isinstance(outcome, ContinuousSolution)
    assert outcome.weights[0] == 0.10
    assert sum(outcome.weights) + outcome.cash_weight == pytest.approx(1.0, abs=1e-15)


def test_a_material_bound_breach_is_numerical_error() -> None:
    problem = _capped()
    solution = _solution(problem, [0.11, 0.60], 0.29)

    failure = _failure(problem, solution)

    assert failure.status == "NUMERICAL_ERROR"
    assert failure.diagnostics[0].code is ErrorCode.SOLVER_RESULT_INVALID
    assert "bounds" in failure.diagnostics[0].message


def test_a_non_finite_weight_is_numerical_error() -> None:
    problem = _capped()
    solution = _solution(problem, [float("nan"), 0.60], 0.40)

    failure = _failure(problem, solution)

    assert failure.status == "NUMERICAL_ERROR"
    assert "non-finite" in failure.diagnostics[0].message


def test_a_cash_leg_that_breaks_the_identity_is_rejected() -> None:
    problem = _capped()
    solution = _solution(problem, [0.10, 0.60], 0.29)

    failure = _failure(problem, solution)

    assert failure.status == "NUMERICAL_ERROR"
    assert "sum to 1" in failure.diagnostics[0].message


def test_cash_outside_its_own_bounds_is_rejected() -> None:
    problem = _capped()
    # Weights are inside the box but the cash cap of 0.20 is exceeded by the
    # only leg the box does not describe.
    solution = _solution(problem, [0.10, 0.85], 0.05)

    outcome = validate_solution(solution, problem)

    # The cash cap is 1.0 here: only the cash constraints bound it, and this
    # problem states none. 0.05 is therefore admissible, which is exactly the
    # consequence of §4.0's "the objective allocates cash" reading.
    assert isinstance(outcome, ContinuousSolution)

    capped_cash = _two_asset_problem(
        [
            _constraint("C1", "MAX_POSITION_WEIGHT", "0.10", target="AAA"),
            _constraint("C2", "MAX_CASH_WEIGHT", "0.20"),
        ]
    )
    rejected = _failure(capped_cash, _solution(capped_cash, [0.10, 0.40], 0.50))

    assert rejected.status == "NUMERICAL_ERROR"
    assert "outside" in rejected.diagnostics[0].message
