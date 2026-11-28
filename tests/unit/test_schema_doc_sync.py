"""Guard against drift between the Agent.md contract and schemas/.

The four input schemas in schemas/ are copies of the contract owned by
Agent.md. This test fails if either side changes without the other.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AGENT_MD = ROOT / "Agent.md"

SCHEMA_FILE_TO_TITLE = {
    "portfolio_state.schema.json": "portfolio_state",
    "market_data.schema.json": "market_data",
    "user_objective.schema.json": "user_objective",
    "calculation_config.schema.json": "calculation_config",
}


def _document_schemas() -> dict[str, dict[str, object]]:
    blocks = re.findall(
        r"```json\s*(.*?)\s*```", AGENT_MD.read_text(encoding="utf-8"), flags=re.DOTALL
    )
    schemas: dict[str, dict[str, object]] = {}
    for block in blocks:
        value = json.loads(block)
        if isinstance(value, dict) and "$schema" in value:
            schemas[str(value["title"])] = value
    return schemas


def test_input_schemas_match_agent_contract() -> None:
    document_schemas = _document_schemas()
    assert set(document_schemas) == set(SCHEMA_FILE_TO_TITLE.values())
    for filename, title in SCHEMA_FILE_TO_TITLE.items():
        schema_path = ROOT / "schemas" / filename
        file_schema = json.loads(schema_path.read_text(encoding="utf-8"))
        assert file_schema == document_schemas[title], (
            f"{filename} drifted from the {title} schema embedded in Agent.md"
        )
