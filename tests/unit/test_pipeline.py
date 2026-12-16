"""The orchestrator wires every stage and returns response dictionaries."""

import copy
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest

from portfolio_rebalancer.pipeline import run_pipeline

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / "examples"
INPUT_FILENAMES = (
    "portfolio_state.json",
    "market_data.json",
    "user_objective.json",
    "calculation_config.json",
)
NOW = datetime(2026, 11, 27, 21, 0, tzinfo=UTC)


def _documents(fixture: str) -> dict[str, Any]:
    return {
        name: json.loads(
            (EXAMPLES_DIR / fixture / name).read_text(encoding="utf-8")
        )
        for name in INPUT_FILENAMES
    }


def _run(fixture: str) -> dict[str, object]:
    documents = _documents(fixture)
    return run_pipeline(
        portfolio_state=documents["portfolio_state.json"],
        market_data=documents["market_data.json"],
        user_objective=documents["user_objective.json"],
        calculation_config=documents["calculation_config.json"],
        now=NOW,
    )


@pytest.mark.parametrize(
    ("fixture", "expected_status"),
    [
        ("valid_minimal", "OK"),
        ("invalid_input", "INPUT_ERROR"),
        ("insufficient_data", "DATA_INSUFFICIENT"),
        ("infeasible_constraints", "INFEASIBLE"),
    ],
)
def test_the_orchestrator_runs_all_four_fixtures(
    fixture: str, expected_status: str
) -> None:
    response = _run(fixture)

    assert response["status"] == expected_status


def test_the_ok_path_reaches_every_stage() -> None:
    response = _run("valid_minimal")

    assert response["proposed_trades"], "discrete allocation must produce trades"
    assert response["constraint_compliance_check"] is not None
    assert response["pre_post_metrics"] is not None
    assert response["realized_gain_loss_summary"] is not None
    assert response["execution_notes"] is not None
    assert response["errors"] is None


def test_the_infeasible_path_carries_a_relaxation_proposal() -> None:
    response = _run("infeasible_constraints")

    assert response["proposed_trades"] == []
    assert response["constraint_relaxation_proposal"] is not None
    assert response["constraint_compliance_check"] is None


def test_a_mutated_objective_does_not_mutate_the_fixture() -> None:
    documents = _documents("valid_minimal")
    original = copy.deepcopy(documents)
    run_pipeline(
        portfolio_state=documents["portfolio_state.json"],
        market_data=documents["market_data.json"],
        user_objective=documents["user_objective.json"],
        calculation_config=documents["calculation_config.json"],
        now=NOW,
    )

    assert documents == original


def test_an_objective_without_hard_constraints_publishes_an_ok_with_no_checks() -> None:
    documents = _documents("valid_minimal")
    documents["user_objective.json"]["text"] = "Maximize the Sharpe ratio."
    documents["user_objective.json"]["structured_constraints"] = []
    response = cast(
        dict[str, Any],
        run_pipeline(
            portfolio_state=documents["portfolio_state.json"],
            market_data=documents["market_data.json"],
            user_objective=documents["user_objective.json"],
            calculation_config=documents["calculation_config.json"],
            now=NOW,
        ),
    )

    assert response["status"] == "OK"
    assert response["errors"] is None
    compliance = response["constraint_compliance_check"]
    assert compliance["all_satisfied"] is True
    assert compliance["rechecked_after_rounding"] is True
    assert compliance["checks"] == []
    assert response["proposed_trades"], "the unconstrained plan still trades"
    rationales = [trade["rationale"] for trade in response["proposed_trades"]]
    assert all("no hard constraints were stated" in text for text in rationales)
    assert all("satisfies every stated limit" not in text for text in rationales)
    assert "no hard constraints were stated" in response["one_paragraph_rationale"]
    assert "no limit was evaluated" in response["one_paragraph_rationale"]


def test_missing_objective_outranks_contradictory_constraints() -> None:
    documents = _documents("infeasible_constraints")
    objective = documents["user_objective.json"]
    assert isinstance(objective, dict)
    del objective["objective_type"]
    del objective["structured_constraints"]
    response = cast(
        dict[str, Any],
        run_pipeline(
            portfolio_state=documents["portfolio_state.json"],
            market_data=documents["market_data.json"],
            user_objective=objective,
            calculation_config=documents["calculation_config.json"],
            now=NOW,
        ),
    )

    assert response["status"] == "INPUT_ERROR"
    errors = response["errors"]
    assert isinstance(errors, list)
    assert [error["code"] for error in errors] == ["INVALID_FIELD_VALUE"]
    assert "no objective" in errors[0]["message"]
    assert response["proposed_trades"] == []
    assert response["constraint_compliance_check"] is None
    assert response["constraint_relaxation_proposal"] is None


def test_normalization_warning_survives_a_later_feasibility_stop() -> None:
    documents = _documents("valid_minimal")
    documents["portfolio_state.json"]["positions"][0]["reported_weight"] = 0.9
    documents["user_objective.json"] = _documents("infeasible_constraints")[
        "user_objective.json"
    ]
    response = cast(
        dict[str, Any],
        run_pipeline(
            portfolio_state=documents["portfolio_state.json"],
            market_data=documents["market_data.json"],
            user_objective=documents["user_objective.json"],
            calculation_config=documents["calculation_config.json"],
            now=NOW,
        ),
    )

    assert response["status"] == "INFEASIBLE"
    assert [warning["code"] for warning in response["warnings"]] == [
        "REPORTED_WEIGHT_MISMATCH"
    ]
    assert response["warnings"][0]["field_path"] == "positions[0].reported_weight"
    assert response["proposed_trades"] == []
    assert response["constraint_relaxation_proposal"] is not None
