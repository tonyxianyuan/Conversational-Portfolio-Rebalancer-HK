"""Every versioned schema under schemas/ must compile under JSON Schema 2020-12."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from jsonschema.validators import validator_for

SCHEMAS_DIR = Path(__file__).resolve().parents[2] / "schemas"


def _schema_paths() -> Iterator[Path]:
    yield from sorted(SCHEMAS_DIR.glob("*.schema.json"))


@pytest.mark.parametrize("path", list(_schema_paths()), ids=lambda p: p.name)
def test_schema_compiles(path: Path) -> None:
    schema = json.loads(path.read_text(encoding="utf-8"))
    validator_for(schema).check_schema(schema)
