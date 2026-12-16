"""Release documents state the licence, scope, disclaimer, and notice condition."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _readme_text() -> str:
    return (ROOT / "README.md").read_text(encoding="utf-8")


def test_license_is_mit() -> None:
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert text.startswith("MIT License\n")
    assert "Permission is hereby granted, free of charge" in text
    assert 'THE SOFTWARE IS PROVIDED "AS IS"' in text


def test_readme_states_scope_and_is_not_investment_advice() -> None:
    normalized = " ".join(_readme_text().split())
    assert "Decision support only." in normalized
    assert "Not investment, legal, or tax advice." in normalized
    assert "No order is sent, no broker is contacted" in normalized
    assert "Known limitations" in normalized
    assert "MIT" in normalized


def test_plan_records_the_bundled_binary_notice_condition() -> None:
    normalized = " ".join((ROOT / "Plan.md").read_text(encoding="utf-8").split())
    assert "Bundled-binary notice obligation (P5.4d)" in normalized
    assert "Apache-2.0" in normalized
    assert "only if a future artifact ever bundles" in normalized
