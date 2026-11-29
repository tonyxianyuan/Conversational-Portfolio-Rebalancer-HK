"""The objective text is a real input channel, not decoration.

Phase 2's definition of done says ambiguity returns ``INPUT_ERROR`` and that
every stated constraint has a canonical ID. Both only hold if the parser is on
the pipeline, so these tests drive the CLI path rather than the parser alone.
"""

import json
from datetime import UTC, datetime
from pathlib import Path

from portfolio_rebalancer.api import run_from_files

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / "examples"
NOW = datetime(2026, 11, 27, 21, 0, tzinfo=UTC)
INPUT_FILENAMES = (
    "portfolio_state.json",
    "market_data.json",
    "user_objective.json",
    "calculation_config.json",
)


def _run(
    group: str,
    objective: dict[str, object],
    directory: Path,
) -> dict[str, object]:
    paths = [EXAMPLES_DIR / group / name for name in INPUT_FILENAMES]
    paths[2] = directory / "user_objective.json"
    paths[2].write_text(json.dumps(objective), encoding="utf-8")
    return json.loads(run_from_files(*paths, now=NOW))  # type: ignore[no-any-return]


def _codes(response: dict[str, object]) -> list[str]:
    errors = response["errors"]
    assert isinstance(errors, list)
    return [str(error["code"]) for error in errors]


def test_ambiguous_text_is_rejected(tmp_path: Path) -> None:
    response = _run(
        "valid_minimal",
        {"text": "Reduce risk a little.", "objective_type": "MINIMIZE_VOLATILITY"},
        tmp_path,
    )

    assert response["status"] == "INPUT_ERROR"
    assert _codes(response) == ["AMBIGUOUS_PHRASE"]
    assert response["proposed_trades"] == []


def test_text_disagreeing_with_the_structured_constraints_is_rejected(
    tmp_path: Path,
) -> None:
    objective = json.loads(
        (EXAMPLES_DIR / "valid_minimal" / "user_objective.json").read_text()
    )
    objective["structured_constraints"][1]["value"] = 0.90

    response = _run("valid_minimal", objective, tmp_path)

    assert response["status"] == "INPUT_ERROR"
    # Both directions are reported: the structured 0.90 is not in the text, and
    # the text's 0.50 is not in the structure.
    assert set(_codes(response)) == {"CONSTRAINT_TEXT_MISMATCH"}


def test_text_only_constraints_still_reach_feasibility(tmp_path: Path) -> None:
    # No structured channel at all: the parsed constraints must be the ones the
    # checks see, otherwise a contradictory request would slip through.
    objective = json.loads(
        (EXAMPLES_DIR / "infeasible_constraints" / "user_objective.json").read_text()
    )
    del objective["structured_constraints"]

    response = _run("infeasible_constraints", objective, tmp_path)

    assert response["status"] == "INFEASIBLE"
    assert _codes(response) == ["CONSTRAINTS_INFEASIBLE"]
    assert "C1" in json.dumps(response["errors"])
