"""Each schema-hardening limit must have at least one rejected counterexample.

These counterexamples live under examples/invalid_input/ with distinct file
names so they do not disturb the four semantic example sets tested elsewhere.
"""

import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = ROOT / "schemas"
INVALID_DIR = ROOT / "examples" / "invalid_input"

# (input file, schema file) -> expected to be rejected by the schema
# Note: user_objective_soft_constraint.json is covered in STEP 4, which adds
# the hard=true-only constraint; it is intentionally absent here.
REJECTED_CASES = {
    "portfolio_state_unknown_risk_metric.json": "portfolio_state.schema.json",
    "market_data_beta_out_of_range.json": "market_data.schema.json",
    "calculation_config_annualization_out_of_range.json": (
        "calculation_config.schema.json"
    ),
}


def _validator(schema_filename: str) -> Draft202012Validator:
    schema = json.loads((SCHEMAS_DIR / schema_filename).read_text(encoding="utf-8"))
    return Draft202012Validator(schema)


@pytest.mark.parametrize(
    ("input_file", "schema_file"),
    sorted(REJECTED_CASES.items()),
)
def test_counterexample_is_rejected(input_file: str, schema_file: str) -> None:
    instance = json.loads((INVALID_DIR / input_file).read_text(encoding="utf-8"))
    errors = list(_validator(schema_file).iter_errors(instance))
    assert errors, f"{input_file} should be rejected by {schema_file} but validated"
