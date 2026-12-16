"""Built artifacts ship the package and contracts, never tests or tooling.

The release decision recorded in the versioned README is that the published
artifact excludes ``tests/``, agent tooling, and local-only contract documents
while git history retains the tests.
These tests unpack the built wheel and source distribution and check the
listing entry by entry before it could be uploaded anywhere.
"""

import shutil
import subprocess
import tarfile
import tempfile
import zipfile
from collections.abc import Iterator
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_NAMES = {
    "calculation_config.schema.json",
    "check_report.schema.json",
    "market_data.schema.json",
    "portfolio_state.schema.json",
    "rebalancing_response.schema.json",
    "user_objective.schema.json",
}
SHARED_EXCLUDED_PREFIXES = (
    "tests/",
    ".workbuddy/",
    ".claude/",
    ".codebuddy/",
    "Agent.md",
    "Architecture.md",
    "Engineering-Standards.md",
    "Plan.md",
    ".venv/",
    "dist/",
)
SDIST_ALLOWED_TOP_LEVEL = {
    ".gitignore",
    "PKG-INFO",
    "README.md",
    "LICENSE",
    "examples",
    "pyproject.toml",
    "schemas",
    "scripts",
    "src",
    "uv.lock",
}


@pytest.fixture(scope="module")
def artifacts() -> Iterator[tuple[list[str], list[str], str, str]]:
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is required to build the release artifacts")

    with tempfile.TemporaryDirectory(prefix="portfolio-rebalancer-artifacts-") as raw:
        out_dir = Path(raw)
        built = subprocess.run(
            [uv, "build", "--out-dir", str(out_dir)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert built.returncode == 0, built.stderr

        wheels = sorted(out_dir.glob("*.whl"))
        sdists = sorted(out_dir.glob("*.tar.gz"))
        assert len(wheels) == 1, wheels
        assert len(sdists) == 1, sdists

        with zipfile.ZipFile(wheels[0]) as archive:
            wheel_names = sorted(archive.namelist())
            metadata_name = next(
                name for name in wheel_names if name.endswith(".dist-info/METADATA")
            )
            metadata = archive.read(metadata_name).decode("utf-8")
            entry_points_name = next(
                name
                for name in wheel_names
                if name.endswith(".dist-info/entry_points.txt")
            )
            entry_points = archive.read(entry_points_name).decode("utf-8")
        with tarfile.open(sdists[0]) as archive:
            top_level = sdists[0].name.removesuffix(".tar.gz")
            sdist_names = sorted(
                member.name.removeprefix(f"{top_level}/")
                for member in archive.getmembers()
                if member.name.startswith(f"{top_level}/")
                and member.name != f"{top_level}/"
            )
        yield wheel_names, sdist_names, metadata, entry_points


def _assert_nothing_excluded(names: list[str]) -> None:
    for name in names:
        assert not name.startswith(SHARED_EXCLUDED_PREFIXES), name


def test_wheel_ships_the_package_contracts_and_typing_marker(
    artifacts: tuple[list[str], list[str], str, str],
) -> None:
    wheel_names, _, metadata, _ = artifacts

    _assert_nothing_excluded(wheel_names)
    assert "portfolio_rebalancer/py.typed" in wheel_names
    assert "portfolio_rebalancer/pipeline.py" in wheel_names
    packaged_schemas = {
        name.removeprefix("portfolio_rebalancer/schemas/")
        for name in wheel_names
        if name.startswith("portfolio_rebalancer/schemas/")
        and name.endswith(".schema.json")
    }
    assert packaged_schemas == SCHEMA_NAMES
    assert not any(name.endswith(".md") for name in wheel_names)
    assert "License-Expression: MIT" in metadata
    assert "License-File: LICENSE" in metadata
    assert any(name.endswith("dist-info/licenses/LICENSE") for name in wheel_names)


def test_wheel_metadata_pins_the_python_range_dependencies_and_console_script(
    artifacts: tuple[list[str], list[str], str, str],
) -> None:
    _, _, metadata, entry_points = artifacts

    assert "Requires-Python: <3.15,>=3.12" in metadata
    for pin in (
        "pyportfolioopt==1.6.0",
        "pydantic==2.14.4",
        "jsonschema==4.26.0",
        "numpy==2.5.5",
        "pandas==3.1.1",
        "scipy==1.18.1",
        "cvxpy==1.9.3",
    ):
        assert f"Requires-Dist: {pin}" in metadata
    lines = [line.strip() for line in entry_points.splitlines()]
    assert "[console_scripts]" in lines
    assert "rebalance = portfolio_rebalancer.api:main" in lines


def test_sdist_ships_sources_docs_examples_and_no_tests_or_tooling(
    artifacts: tuple[list[str], list[str], str, str],
) -> None:
    _, sdist_names, _, _ = artifacts

    _assert_nothing_excluded(sdist_names)
    assert not any(name.startswith("tests") for name in sdist_names)
    top_level = {name.split("/", 1)[0] for name in sdist_names}
    assert top_level <= SDIST_ALLOWED_TOP_LEVEL
    for required in (
        "LICENSE",
        "README.md",
        "pyproject.toml",
        "uv.lock",
        "examples/README.md",
        "scripts/sync_schemas.py",
        "scripts/check_reproducibility.py",
        "src/portfolio_rebalancer/py.typed",
        "src/portfolio_rebalancer/api.py",
        "src/portfolio_rebalancer/pipeline.py",
    ):
        assert required in sdist_names
    mirrored = {
        name.removeprefix("schemas/")
        for name in sdist_names
        if name.startswith("schemas/")
    }
    assert mirrored == SCHEMA_NAMES


def test_git_history_still_retains_the_excluded_tests() -> None:
    result = subprocess.run(
        ["git", "ls-files", "tests"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        pytest.skip("git metadata is not available to this checkout")
    tracked = result.stdout.splitlines()
    assert "tests/unit/test_pipeline.py" in tracked
    assert "tests/regression/test_documented_findings.py" in tracked
