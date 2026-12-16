"""Smoke test the built wheel: install it outside the tree and run its CLI.

The module-scoped fixture builds a fresh wheel into a temporary directory,
creates a throwaway virtual environment, installs the wheel into it, and hands
back the installed console-script path. The test then copies a fixture to a
temporary directory that is not inside the repository and runs the installed
``rebalance`` command with the repository's ``PYTHONPATH`` removed, so a CLI
that accidentally depends on the source tree fails here.
"""

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = ROOT / "examples"
RESPONSE_SCHEMA_PATH = ROOT / "schemas" / "rebalancing_response.schema.json"
INPUT_FILENAMES = (
    "portfolio_state.json",
    "market_data.json",
    "user_objective.json",
    "calculation_config.json",
)


def _console_script(venv: Path) -> Path:
    if os.name == "nt":
        return venv / "Scripts" / "rebalance.exe"
    return venv / "bin" / "rebalance"


@pytest.fixture(scope="module")
def installed_cli(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is required to build and install the wheel")
    if sys.executable is None:
        pytest.skip("no interpreter path available to seed the virtual environment")

    base = tmp_path_factory.mktemp("installed-wheel")
    wheel_dir = base / "dist"
    build = subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(wheel_dir)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert build.returncode == 0, build.stderr
    wheels = sorted(wheel_dir.glob("*.whl"))
    assert len(wheels) == 1, wheels

    venv = base / "venv"
    created = subprocess.run(
        [uv, "venv", str(venv), "--python", sys.executable],
        cwd=base,
        capture_output=True,
        text=True,
        check=False,
    )
    assert created.returncode == 0, created.stderr
    installed = subprocess.run(
        [uv, "pip", "install", "--python", str(venv_python(venv)), str(wheels[0])],
        cwd=base,
        capture_output=True,
        text=True,
        check=False,
    )
    assert installed.returncode == 0, installed.stderr

    cli = _console_script(venv)
    assert cli.exists(), f"console script was not installed at {cli}"
    yield cli


def venv_python(venv: Path) -> Path:
    if os.name == "nt":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def _without_pythonpath() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if key != "PYTHONPATH"}


def _response_errors(response: object) -> list[str]:
    schema = json.loads(RESPONSE_SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    return [error.message for error in validator.iter_errors(response)]


def test_installed_cli_validates_a_fixture_outside_the_repository(
    installed_cli: Path,
    tmp_path: Path,
) -> None:
    fixture_dir = tmp_path / "fixture"
    fixture_dir.mkdir()
    paths: list[str] = []
    for name in INPUT_FILENAMES:
        target = fixture_dir / name
        shutil.copyfile(EXAMPLES_DIR / "valid_minimal" / name, target)
        paths.append(str(target))

    completed = subprocess.run(
        [str(installed_cli), *paths],
        cwd=tmp_path,
        env=_without_pythonpath(),
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    response: dict[str, Any] = json.loads(completed.stdout)
    assert _response_errors(response) == []
    assert response["status"] == "OK"
    assert response["errors"] is None
    assert response["proposed_trades"]
    records: list[dict[str, Any]] = [
        json.loads(line) for line in completed.stderr.splitlines() if line.strip()
    ]
    assert records
    assert records[-1]["event"] == "validation_completed"
    assert records[-1]["status"] == "OK"
