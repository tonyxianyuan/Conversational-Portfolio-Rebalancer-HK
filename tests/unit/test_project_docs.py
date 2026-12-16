"""Release documents state scope, disclaimer, limitations, and match the code."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src" / "portfolio_rebalancer"
LOCAL_ONLY_DOCS = ("Agent.md", "Architecture.md", "Engineering-Standards.md")


def _normalized(path: Path) -> str:
    return " ".join(path.read_text(encoding="utf-8").split())


def _local_doc(name: str) -> Path:
    path = ROOT / name
    if not path.is_file():
        pytest.skip(f"{name} is local-only and absent from a public checkout")
    return path


def _readme_text() -> str:
    return (ROOT / "README.md").read_text(encoding="utf-8")


def test_license_is_mit() -> None:
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert text.startswith("MIT License\n")
    assert "Permission is hereby granted, free of charge" in text
    assert 'THE SOFTWARE IS PROVIDED "AS IS"' in text


def test_readme_states_scope_and_is_not_investment_advice() -> None:
    normalized = _normalized(ROOT / "README.md")
    assert "Decision support only." in normalized
    assert "Not investment, legal, or tax advice." in normalized
    assert "No order is sent, no broker is contacted" in normalized
    assert "Known limitations" in normalized
    assert "MIT" in normalized


def test_readme_records_the_bundled_binary_notice_condition() -> None:
    normalized = _normalized(ROOT / "README.md")
    assert "Apache-2.0" in normalized
    assert "no Apache-2.0 NOTICE is redistributed" in normalized
    assert "bundles, vendors, or ships a binary" in normalized
    assert "must be re-checked before such a release" in normalized
    assert "Plan.md" not in normalized


def test_agent_document_has_an_explicit_known_limitations_section() -> None:
    text = _normalized(_local_doc("Agent.md"))
    assert "## 7. Known Limitations" in text
    for phrase in (
        "No tax modelling.",
        "gross trade notional",
        "four daily rows",
        "10% trade-to-20-day-average-volume cutoff",
        "pairs only",
        "hand-written illustrative output",
    ):
        assert phrase in text


def test_readme_known_limitations_cover_every_disclosed_residual() -> None:
    text = _normalized(ROOT / "README.md")
    for phrase in (
        "Known limitations",
        "gross trade notional",
        "four daily rows",
        "statistically illustrative",
        "10% trade-to-20-day-average-volume cutoff",
        "single constraint changes and pairs, not larger combinations",
        "hand-written",
        "no tax estimate is modelled",
    ):
        assert phrase in text
    assert "hand-written illustrative response" in text
    assert "not shipped in the wheel or source distribution" in text
    assert "tests/golden" not in text


def test_architecture_matches_the_implemented_module_boundaries() -> None:
    text = _normalized(_local_doc("Architecture.md"))
    for phrase in (
        "Pipeline Orchestrator",
        "lives in `pipeline.py`",
        "logging_config.py",
        "Agent.md` §7",
        "exclude `tests/`",
    ):
        assert phrase in text


def test_standards_module_tree_lists_the_actual_modules_and_test_directories() -> None:
    text = _local_doc("Engineering-Standards.md").read_text(encoding="utf-8")
    assert "```text\nsrc/portfolio_rebalancer/" in text
    block = text.split("```text\nsrc/portfolio_rebalancer/", 1)[1].split("```", 1)[0]
    package_head = block.split("\nscripts/", 1)[0]
    listed_modules = {
        line.strip()
        for line in package_head.splitlines()
        if not line.startswith("    ") and line.strip().endswith(".py")
    }
    actual_modules = {path.name for path in SRC_DIR.glob("*.py")}
    assert listed_modules == actual_modules

    for directory in ("unit/", "integration/", "regression/", "packaging/", "golden/"):
        assert f"  {directory}" in block
        assert (ROOT / "tests" / directory.rstrip("/")).is_dir()
    assert "check_reproducibility.py" in block
    assert "sync_schemas.py" in block
    for stale in ("tax.py", "wash-sale", "Keep example configuration in `config/`"):
        assert stale not in text


def test_docs_describe_the_preflight_report_and_real_data_guide() -> None:
    readme = _normalized(ROOT / "README.md")
    examples = _normalized(ROOT / "examples" / "README.md")

    assert "--check-only" in readme
    assert "check_report.schema.json" in readme
    assert "common rejection" not in readme.lower()
    assert "Preparing a file from a real market-data export" in examples
    assert "split-adjusted" in examples
    assert "--check-only" in examples
    for local_only in LOCAL_ONLY_DOCS:
        assert local_only not in readme
        assert local_only not in examples

    if (ROOT / "Agent.md").is_file():
        agent = _normalized(ROOT / "Agent.md")
        assert "### 4.10 Check-Only Preflight Report" in agent
        assert "check_report.schema.json" in agent
    if (ROOT / "Architecture.md").is_file():
        architecture = _normalized(ROOT / "Architecture.md")
        assert "run_preflight" in architecture
        assert "check_report" in architecture


def test_standards_names_the_schema_bundle_mirror_logging_and_checks() -> None:
    schema_files = sorted(
        path.name for path in (SRC_DIR / "schemas").glob("*.schema.json")
    )
    assert len(schema_files) == 6
    response_schema = json.loads(
        (ROOT / "schemas" / "rebalancing_response.schema.json").read_text(
            encoding="utf-8"
        )
    )
    assert response_schema["title"] == "rebalancing_response"

    if (ROOT / "Engineering-Standards.md").is_file():
        standards = _normalized(ROOT / "Engineering-Standards.md")
        assert "src/portfolio_rebalancer/schemas/" in standards
        assert "scripts/sync_schemas.py" in standards
        assert "check_reproducibility.py" in standards
        assert "logging_config.py" in standards
