"""Analytic feasibility decides the §4.0 status before any solver is called."""

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

from portfolio_rebalancer.api import run_from_files
from portfolio_rebalancer.feasibility import constraints_from_objective
from portfolio_rebalancer.models import ConstraintUnit, UserObjective

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / "examples"
NOW = datetime(2026, 11, 27, 21, 0, tzinfo=UTC)
INPUT_FILENAMES = (
    "portfolio_state.json",
    "market_data.json",
    "user_objective.json",
    "calculation_config.json",
)


def _paths(group: str) -> tuple[Path, Path, Path, Path]:
    return tuple(EXAMPLES_DIR / group / name for name in INPUT_FILENAMES)  # type: ignore[return-value]


def _run_with_objective(
    group: str,
    objective: dict[str, object],
    directory: Path,
) -> dict[str, object]:
    paths = list(_paths(group))
    paths[2] = directory / "user_objective.json"
    paths[2].write_text(json.dumps(objective), encoding="utf-8")
    return json.loads(run_from_files(*paths, now=NOW))  # type: ignore[no-any-return]


def _error_codes(response: dict[str, object]) -> list[str]:
    errors = response["errors"]
    assert isinstance(errors, list)
    return [str(error["code"]) for error in errors]


def test_infeasible_fixture_is_detected_analytically() -> None:
    response = json.loads(run_from_files(*_paths("infeasible_constraints"), now=NOW))

    assert response["status"] == "INFEASIBLE"
    assert response["proposed_trades"] == []
    assert response["errors"][0]["code"] == "CONSTRAINTS_INFEASIBLE"
    message = response["errors"][0]["message"]
    assert "C1" in message and "C2" in message
    assert "minimum weight 0.2 exceeds the maximum weight 0.1" in message
    assert response["errors"][0]["field_path"] == "structured_constraints"
    # P2.3 answers §4.8's "with a relaxation proposal" on the same response.
    proposal = response["constraint_relaxation_proposal"]
    assert proposal["infeasible_constraint_ids"] == ["C1", "C2"]
    assert proposal["requires_user_approval"] is True


def test_proven_contradiction_outranks_an_unevaluable_constraint(
    tmp_path: Path,
) -> None:
    # §4.0 ranks INFEASIBLE (rule 2) above DATA_INSUFFICIENT (rule 3), so a
    # tracking limit with no covariance must not hide the contradiction.
    objective = json.loads(
        (EXAMPLES_DIR / "insufficient_data" / "user_objective.json").read_text()
    )
    objective["structured_constraints"] = [
        {
            "id": "C1",
            "type": "MIN_POSITION_WEIGHT",
            "target": "AAA",
            "value": 0.20,
            "unit": "DECIMAL",
            "hard": True,
        },
        {
            "id": "C2",
            "type": "MAX_POSITION_WEIGHT",
            "target": "AAA",
            "value": 0.10,
            "unit": "DECIMAL",
            "hard": True,
        },
        {
            "id": "C3",
            "type": "MAX_TRACKING_ERROR",
            "value": 0.01,
            "unit": "DECIMAL",
            "hard": True,
        },
    ]

    response = _run_with_objective("insufficient_data", objective, tmp_path)

    assert response["status"] == "INFEASIBLE"
    codes = _error_codes(response)
    assert codes[0] == "CONSTRAINTS_INFEASIBLE"
    # The unknown is still reported, but it cannot change the verdict.
    assert codes[1:] == ["MISSING_VOLATILITY"]


def test_unevaluable_constraint_is_data_insufficient_not_infeasible(
    tmp_path: Path,
) -> None:
    # The insufficient_data set has no covariance, so a volatility limit is
    # unevaluable rather than contradictory (§4.0 rule 3, not rule 2).
    objective = json.loads(
        (EXAMPLES_DIR / "insufficient_data" / "user_objective.json").read_text()
    )
    objective["structured_constraints"] = [
        {
            "id": "C1",
            "type": "MAX_VOLATILITY",
            "value": 0.10,
            "unit": "DECIMAL",
            "hard": True,
        }
    ]

    response = _run_with_objective("insufficient_data", objective, tmp_path)

    assert response["status"] == "DATA_INSUFFICIENT"
    assert _error_codes(response) == ["MISSING_VOLATILITY"]
    assert response["proposed_trades"] == []


def test_structured_constraints_keep_ids_values_and_exclusions() -> None:
    objective = UserObjective.model_validate(
        {
            "text": "Exclude AAA and keep BBB below 30%.",
            "structured_constraints": [
                {"id": "C1", "type": "EXCLUDE_TICKER", "target": "AAA", "hard": True},
                {
                    "id": "C2",
                    "type": "MAX_POSITION_WEIGHT",
                    "target": "BBB",
                    "value": 0.30,
                    "unit": ConstraintUnit.DECIMAL,
                    "hard": True,
                    "source_text": "keep BBB below 30%",
                },
            ],
        }
    )

    constraints = constraints_from_objective(objective)

    assert [(item.id, item.type, item.target) for item in constraints] == [
        ("C1", "EXCLUDE_TICKER", "AAA"),
        ("C2", "MAX_POSITION_WEIGHT", "BBB"),
    ]
    # An exclusion has no numeric limit, so it must not acquire one.
    assert constraints[0].value is None
    assert constraints[0].unit is None
    assert constraints[0].source_text == "C1"
    assert constraints[1].value == Decimal("0.30")
    assert constraints[1].unit is ConstraintUnit.DECIMAL
    assert constraints[1].source_text == "keep BBB below 30%"
