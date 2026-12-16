"""Every public status is reachable, and no failure leaks or crashes.

The pipeline returns typed failures as response dictionaries; unexpected
exceptions are mapped to a fixed status carrying only the exception class name.
Serialisation failures become OUTPUT_VALIDATION_FAILED with the real contract
paths, and the last-resort CLI boundary returns the fixed fallback with exit
code 2 instead of a traceback.
"""

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from portfolio_rebalancer import api, pipeline
from portfolio_rebalancer.api import main, run_from_files

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / "examples"
SCHEMA_PATH = ROOT / "schemas" / "rebalancing_response.schema.json"
INPUT_FILENAMES = (
    "portfolio_state.json",
    "market_data.json",
    "user_objective.json",
    "calculation_config.json",
)
NOW = datetime(2026, 11, 27, 21, 0, tzinfo=UTC)
PUBLIC_STATUSES = {
    "OK",
    "INPUT_ERROR",
    "INFEASIBLE",
    "DATA_INSUFFICIENT",
    "OPTIMIZATION_FAILED",
    "NUMERICAL_ERROR",
    "OUTPUT_VALIDATION_FAILED",
}


def _validate(response: object) -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    errors = list(
        Draft202012Validator(schema, format_checker=FormatChecker()).iter_errors(
            response
        )
    )
    assert not errors, f"response violates the schema: {errors}"


def _paths(fixture: str) -> tuple[Path, Path, Path, Path]:
    return tuple(  # type: ignore[return-value]
        EXAMPLES_DIR / fixture / name for name in INPUT_FILENAMES
    )


def _documents(fixture: str) -> dict[str, Any]:
    return {
        name: json.loads(
            (EXAMPLES_DIR / fixture / name).read_text(encoding="utf-8")
        )
        for name in INPUT_FILENAMES
    }


def _write(documents: dict[str, Any], directory: Path) -> tuple[Path, Path, Path, Path]:
    paths = []
    for name in INPUT_FILENAMES:
        path = directory / name
        path.write_text(json.dumps(documents[name]), encoding="utf-8")
        paths.append(path)
    return (paths[0], paths[1], paths[2], paths[3])


def test_every_public_status_is_reachable(tmp_path: Path) -> None:
    reached: dict[str, dict[str, Any]] = {}
    for fixture in (
        "valid_minimal",
        "invalid_input",
        "insufficient_data",
        "infeasible_constraints",
    ):
        reached[fixture] = json.loads(run_from_files(*_paths(fixture), now=NOW))

    numerical = _documents("valid_minimal")
    numerical["market_data.json"]["correlation_matrix_90d"]["values"] = [
        [1.0, 0.99, -0.99],
        [0.99, 1.0, 0.99],
        [-0.99, 0.99, 1.0],
    ]
    reached["non_psd"] = json.loads(
        run_from_files(*_write(numerical, tmp_path), now=NOW)
    )

    solver = _documents("valid_minimal")
    solver["calculation_config.json"]["optimization"]["max_iterations"] = 1
    reached["solver"] = json.loads(
        run_from_files(*_write(solver, tmp_path), now=NOW)
    )

    statuses = {name: response["status"] for name, response in reached.items()}
    assert statuses == {
        "valid_minimal": "OK",
        "invalid_input": "INPUT_ERROR",
        "insufficient_data": "DATA_INSUFFICIENT",
        "infeasible_constraints": "INFEASIBLE",
        "non_psd": "NUMERICAL_ERROR",
        "solver": "OPTIMIZATION_FAILED",
    }
    for response in reached.values():
        _validate(response)


def test_a_contract_violation_from_run_from_files_becomes_a_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_response(*_: object, **__: object) -> dict[str, object]:
        return {"status": "OK"}

    monkeypatch.setattr(pipeline, "build_ok_response", broken_response)

    response = json.loads(run_from_files(*_paths("valid_minimal"), now=NOW))

    _validate(response)
    assert response["status"] == "OUTPUT_VALIDATION_FAILED"
    assert response["errors"][0]["code"] == "OUTPUT_VALIDATION_FAILED"
    assert "required property" in response["errors"][0]["message"]
    assert response["proposed_trades"] == []


def test_an_arithmetic_stage_failure_is_numerical_error_without_the_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def explode(*_: object, **__: object) -> object:
        raise OverflowError("AAA 10000 secret arithmetic")

    monkeypatch.setattr(pipeline, "analyse", explode)

    response = json.loads(run_from_files(*_paths("valid_minimal"), now=NOW))

    _validate(response)
    assert response["status"] == "NUMERICAL_ERROR"
    assert response["proposed_trades"] == []
    assert response["constraint_compliance_check"] is None
    assert response["data_timestamp"] == "2026-11-27T21:00:00Z"
    error = response["errors"][0]
    assert error["code"] == "METRIC_NOT_FINITE"
    assert "OverflowError" in error["message"]
    serialized = json.dumps(response)
    for leaked in ("AAA", "10000", "secret arithmetic"):
        assert leaked not in serialized


def test_a_stage_value_error_is_output_validation_failed_without_the_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def explode(*_: object, **__: object) -> object:
        raise ValueError("client AAA held 10000 shares")

    monkeypatch.setattr(pipeline, "execution_plan", explode)

    response = json.loads(run_from_files(*_paths("valid_minimal"), now=NOW))

    _validate(response)
    assert response["status"] == "OUTPUT_VALIDATION_FAILED"
    assert response["proposed_trades"] == []
    assert response["errors"][0]["code"] == "OUTPUT_VALIDATION_FAILED"
    assert "ValueError" in response["errors"][0]["message"]
    serialized = json.dumps(response)
    for leaked in ("AAA", "10000", "client"):
        assert leaked not in serialized


def test_an_unexpected_cli_exception_uses_the_fixed_fallback_with_exit_code_2(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def explode(*_: object, **__: object) -> object:
        raise RuntimeError("AAA 10000 secret state")

    monkeypatch.setattr(api, "run_pipeline", explode)

    exit_code = main([str(path) for path in _paths("valid_minimal")])
    captured = capsys.readouterr()

    response = json.loads(captured.out)
    _validate(response)
    assert response["status"] == "OUTPUT_VALIDATION_FAILED"
    assert response["errors"][0]["code"] == "OUTPUT_VALIDATION_FAILED"
    assert exit_code == 2
    combined = captured.out + captured.err
    assert "Traceback" not in combined
    for leaked in ("AAA", "10000", "secret state"):
        assert leaked not in combined


def test_the_public_status_set_matches_the_schema_enum() -> None:
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert set(schema["properties"]["status"]["enum"]) == PUBLIC_STATUSES

