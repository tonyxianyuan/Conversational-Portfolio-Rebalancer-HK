"""The continuous problem: aligned matrices, box bounds, and the budget."""

import json
from dataclasses import replace
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from portfolio_rebalancer.codes import ErrorCode
from portfolio_rebalancer.constraints import ParsedConstraint
from portfolio_rebalancer.models import ConstraintUnit, ObjectiveType, PipelineFailure
from portfolio_rebalancer.normalization import NormalizedState, normalize
from portfolio_rebalancer.numerical import CovarianceResult
from portfolio_rebalancer.optimization import (
    OptimizationProblem,
    build_problem,
)
from portfolio_rebalancer.validation import ValidatedInputs, validate_inputs

ROOT = Path(__file__).resolve().parents[2]
VALID_DIR = ROOT / "examples" / "valid_minimal"
NOW = datetime(2026, 11, 27, 21, 0, tzinfo=UTC)


def document(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((VALID_DIR / name).read_text(encoding="utf-8"))
    return loaded


def _state(
    portfolio_state: dict[str, Any] | None = None,
    market_data: dict[str, Any] | None = None,
) -> tuple[NormalizedState, ValidatedInputs]:
    validated = validate_inputs(
        portfolio_state or document("portfolio_state.json"),
        market_data or document("market_data.json"),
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
    *,
    value: str | None = None,
    target: str | None = None,
) -> ParsedConstraint:
    return ParsedConstraint(
        id=identifier,
        type=constraint_type,  # type: ignore[arg-type]
        target=target,
        value=None if value is None else Decimal(value),
        unit=ConstraintUnit.DECIMAL,
        source_text="test clause",
    )


def _problem(
    constraints: list[ParsedConstraint] | None = None,
    objective: ObjectiveType = ObjectiveType.MINIMIZE_VOLATILITY,
    *,
    portfolio_state: dict[str, Any] | None = None,
    market_data: dict[str, Any] | None = None,
) -> OptimizationProblem:
    state, validated = _state(portfolio_state, market_data)
    return _problem_from(build_problem(state, validated, constraints or [], objective))


def _problem_from(
    outcome: OptimizationProblem | PipelineFailure,
) -> OptimizationProblem:
    assert isinstance(outcome, OptimizationProblem), outcome
    return outcome


def _failure(outcome: object) -> PipelineFailure:
    assert isinstance(outcome, PipelineFailure), outcome
    return outcome


# Variances and covariances implied by the fixture: volatility 0.22, 0.16, 0.18
# with correlations 0.25 (AAA-BBB), 0.30 (AAA-CCC), 0.20 (BBB-CCC).
EXPECTED_COVARIANCE = np.array(
    [
        [0.22 * 0.22, 0.25 * 0.22 * 0.16, 0.30 * 0.22 * 0.18],
        [0.25 * 0.22 * 0.16, 0.16 * 0.16, 0.20 * 0.16 * 0.18],
        [0.30 * 0.22 * 0.18, 0.20 * 0.16 * 0.18, 0.18 * 0.18],
    ]
)


def test_the_universe_axis_is_alphabetical_whatever_the_document_order() -> None:
    market = document("market_data.json")
    market["assets"] = list(reversed(market["assets"]))
    matrix = market["correlation_matrix_90d"]
    reversed_order = ["CCC", "BBB", "AAA"]
    index = [matrix["tickers"].index(ticker) for ticker in reversed_order]
    original = matrix["values"]
    matrix["tickers"] = reversed_order
    matrix["values"] = [[original[i][j] for j in index] for i in index]

    problem = _problem(market_data=market)

    assert problem.tickers == ("AAA", "BBB", "CCC")
    assert problem.covariance is not None
    np.testing.assert_allclose(problem.covariance, EXPECTED_COVARIANCE, atol=1e-12)


def test_matrices_are_reordered_by_name_not_by_position() -> None:
    """A covariance supplied in another ticker order still lands on the right axis.

    Normalization already builds it in universe order, so this replaces the
    result with a shuffled one: the permutation is cheap insurance, and a silent
    positional read would put CCC's variance on AAA.
    """

    state, validated = _state()
    covariance = state.covariance
    assert covariance is not None
    shuffled_order = ("CCC", "BBB", "AAA")
    index = [covariance.tickers.index(ticker) for ticker in shuffled_order]
    shuffled = CovarianceResult(
        tickers=shuffled_order,
        values=covariance.values[np.ix_(index, index)],
        report=covariance.report,
    )

    outcome = build_problem(
        replace(state, covariance=shuffled),
        validated,
        [],
        ObjectiveType.MINIMIZE_VOLATILITY,
    )

    problem = _problem_from(outcome)
    assert problem.tickers == ("AAA", "BBB", "CCC")
    assert problem.covariance is not None
    np.testing.assert_allclose(problem.covariance, EXPECTED_COVARIANCE, atol=1e-12)


def test_a_covariance_that_names_another_universe_is_a_numerical_error() -> None:
    state, validated = _state()
    covariance = state.covariance
    assert covariance is not None
    narrow = CovarianceResult(
        tickers=("AAA", "BBB"),
        values=covariance.values[:2, :2],
        report=covariance.report,
    )

    failure = _failure(
        build_problem(
            replace(state, covariance=narrow),
            validated,
            [],
            ObjectiveType.MINIMIZE_VOLATILITY,
        )
    )

    assert failure.status == "NUMERICAL_ERROR"
    assert failure.diagnostics[0].code is ErrorCode.CORRELATION_UNIVERSE_MISMATCH
    assert "CCC" in failure.diagnostics[0].message


def test_expected_returns_follow_the_universe_axis() -> None:
    problem = _problem(objective=ObjectiveType.MAXIMIZE_SHARPE)

    assert problem.expected_returns is not None
    np.testing.assert_allclose(problem.expected_returns, [0.09, 0.06, 0.05])


def test_an_exclusion_pins_its_position_to_zero() -> None:
    problem = _problem([_constraint("C1", "EXCLUDE_TICKER", target="BBB")])

    assert problem.tickers == ("AAA", "BBB", "CCC")
    assert problem.lower[1] == pytest.approx(0.0)
    assert problem.upper[1] == pytest.approx(0.0)
    assert problem.upper[0] == pytest.approx(1.0)


def test_bounds_follow_the_stated_limits() -> None:
    problem = _problem(
        [
            _constraint("C1", "MIN_POSITION_WEIGHT", value="0.10", target="AAA"),
            _constraint("C2", "MAX_POSITION_WEIGHT", value="0.40", target="AAA"),
            _constraint("C3", "MIN_CASH_WEIGHT", value="0.05"),
            _constraint("C4", "MAX_CASH_WEIGHT", value="0.30"),
        ]
    )

    assert problem.lower[0] == pytest.approx(0.10)
    assert problem.upper[0] == pytest.approx(0.40)
    assert problem.cash.floor == pytest.approx(0.05)
    assert problem.cash.cap == pytest.approx(0.30)


def test_todays_weights_share_the_budget_with_cash() -> None:
    problem = _problem()

    total = float(problem.current_weights.sum()) + problem.cash.current_weight
    assert total == pytest.approx(1.0, abs=1e-12)
    # NAV is 15,000 + 100,000 + 80,000 + 10,000 HKD.
    assert problem.cash.current_weight == pytest.approx(10_000 / 205_000)


def test_caps_that_cannot_reach_the_budget_are_infeasible() -> None:
    state, validated = _state()
    constraints = [
        _constraint("C1", "MAX_POSITION_WEIGHT", value="0.10", target="AAA"),
        _constraint("C2", "MAX_POSITION_WEIGHT", value="0.10", target="BBB"),
        _constraint("C3", "MAX_POSITION_WEIGHT", value="0.10", target="CCC"),
        _constraint("C4", "MAX_CASH_WEIGHT", value="0.10"),
    ]

    failure = _failure(
        build_problem(state, validated, constraints, ObjectiveType.MINIMIZE_VOLATILITY)
    )

    assert failure.status == "INFEASIBLE"
    assert failure.diagnostics[0].code is ErrorCode.CONSTRAINTS_INFEASIBLE
    assert "at most 0.4" in failure.diagnostics[0].message


def test_floors_that_exceed_the_budget_are_infeasible() -> None:
    state, validated = _state()
    constraints = [
        _constraint("C1", "MIN_POSITION_WEIGHT", value="0.50", target="AAA"),
        _constraint("C2", "MIN_POSITION_WEIGHT", value="0.50", target="BBB"),
        _constraint("C3", "MIN_CASH_WEIGHT", value="0.20"),
    ]

    failure = _failure(
        build_problem(state, validated, constraints, ObjectiveType.MINIMIZE_VOLATILITY)
    )

    assert failure.status == "INFEASIBLE"
    assert "at least 1.2" in failure.diagnostics[0].message


def test_missing_expected_returns_stop_a_sharpe_problem() -> None:
    market = document("market_data.json")
    market["assets"][0]["expected_return_annual"] = None
    state, validated = _state(market_data=market)

    failure = _failure(
        build_problem(state, validated, [], ObjectiveType.MAXIMIZE_SHARPE)
    )

    assert failure.status == "DATA_INSUFFICIENT"
    assert failure.diagnostics[0].code is ErrorCode.MISSING_EXPECTED_RETURN
    assert "AAA" in failure.diagnostics[0].message


def test_missing_volatility_stops_a_volatility_problem() -> None:
    market = document("market_data.json")
    for asset in market["assets"]:
        asset["volatility_annual"] = None
    state, validated = _state(market_data=market)

    failure = _failure(
        build_problem(state, validated, [], ObjectiveType.MINIMIZE_VOLATILITY)
    )

    assert failure.status == "DATA_INSUFFICIENT"
    assert failure.diagnostics[0].code is ErrorCode.MISSING_VOLATILITY


def test_turnover_needs_neither_risk_nor_returns() -> None:
    market = document("market_data.json")
    for asset in market["assets"]:
        asset["volatility_annual"] = None
        asset["expected_return_annual"] = None

    problem = _problem(objective=ObjectiveType.MINIMIZE_TURNOVER, market_data=market)

    assert problem.covariance is None
    assert problem.expected_returns is None


def test_tracking_error_without_a_benchmark_is_missing_data() -> None:
    portfolio = document("portfolio_state.json")
    del portfolio["benchmark"]
    state, validated = _state(portfolio_state=portfolio)

    failure = _failure(
        build_problem(state, validated, [], ObjectiveType.MINIMIZE_TRACKING_ERROR)
    )

    assert failure.status == "DATA_INSUFFICIENT"
    assert failure.diagnostics[0].code is ErrorCode.MISSING_BENCHMARK
