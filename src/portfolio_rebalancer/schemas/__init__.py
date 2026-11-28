"""Bundled JSON Schema contracts shipped with the package.

This directory is the single machine-readable source of truth. The
repository-root ``schemas/`` directory is a review mirror generated from
these files by ``scripts/sync_schemas.py``, and a test asserts that the two
copies are byte-identical. Load the schemas with
``importlib.resources.files("portfolio_rebalancer.schemas")`` so an installed
wheel resolves them without relying on the source-tree layout.
"""
