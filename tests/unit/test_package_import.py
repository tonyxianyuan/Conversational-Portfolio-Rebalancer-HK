"""Package import smoke test for the Phase 0 scaffold."""

import portfolio_rebalancer


def test_package_imports_with_version() -> None:
    assert portfolio_rebalancer.__version__ == "0.1.0"
