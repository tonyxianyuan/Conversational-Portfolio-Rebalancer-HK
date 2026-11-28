"""Fixture validation: every example produces its documented schema outcome.

Semantic outcomes (INPUT_ERROR vs INFEASIBLE vs DATA_INSUFFICIENT final
statuses) are enforced by later phases; Phase 0 proves that the fixtures
exercise the intended schema-validation paths.
"""

import json
from pathlib import Path
from typing import cast

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / "examples"
SCHEMAS_DIR = ROOT / "schemas"

INPUT_FILE_TO_SCHEMA = {
    "portfolio_state.json": "portfolio_state.schema.json",
    "market_data.json": "market_data.schema.json",
    "user_objective.json": "user_objective.schema.json",
    "calculation_config.json": "calculation_config.schema.json",
}

EXPECTED_SCHEMA_VALID = {
    "valid_minimal": True,
    "invalid_input": False,
    "infeasible_constraints": True,
    "insufficient_data": True,
}


def _load_schema(schema_filename: str) -> dict[str, object]:
    schema_path = SCHEMAS_DIR / schema_filename
    schema_json = json.loads(schema_path.read_text(encoding="utf-8"))
    return cast("dict[str, object]", schema_json)


@pytest.mark.parametrize("example", sorted(EXPECTED_SCHEMA_VALID))
def test_example_contains_all_four_inputs(example: str) -> None:
    for filename in INPUT_FILE_TO_SCHEMA:
        assert (EXAMPLES_DIR / example / filename).is_file(), (
            f"{example}/{filename} is missing"
        )


@pytest.mark.parametrize(
    ("example", "expected_valid"),
    sorted(EXPECTED_SCHEMA_VALID.items()),
    ids=[name for name, _ in sorted(EXPECTED_SCHEMA_VALID.items())],
)
def test_example_schema_outcome(example: str, expected_valid: bool) -> None:
    error_messages: list[str] = []
    for filename, schema_filename in INPUT_FILE_TO_SCHEMA.items():
        instance_path = EXAMPLES_DIR / example / filename
        instance = json.loads(instance_path.read_text(encoding="utf-8"))
        validator = Draft202012Validator(_load_schema(schema_filename))
        for error in validator.iter_errors(instance):
            error_messages.append(f"{filename}: {error.message} at {list(error.path)}")
    assert (not error_messages) == expected_valid, (
        f"{example} outcome mismatch: {error_messages}"
    )


def test_invalid_input_fails_only_portfolio_state() -> None:
    failing_files: list[str] = []
    for filename, schema_filename in INPUT_FILE_TO_SCHEMA.items():
        instance = json.loads(
            (EXAMPLES_DIR / "invalid_input" / filename).read_text(encoding="utf-8")
        )
        validator = Draft202012Validator(_load_schema(schema_filename))
        if list(validator.iter_errors(instance)):
            failing_files.append(filename)
    assert failing_files == ["portfolio_state.json"]
