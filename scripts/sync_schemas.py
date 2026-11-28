"""Copy the packaged schema bundle into the repository-root review mirror.

The packaged copy (``src/portfolio_rebalancer/schemas``) is the source of
truth; ``schemas/`` at the repository root exists only so reviewers can read
the contracts without opening the package. The copy is one-way: package to
mirror, never the reverse. Running with ``--check`` compares without writing,
which is what CI and reviewers need to prove the mirror is current.

Usage:
    uv run python scripts/sync_schemas.py          # update the mirror
    uv run python scripts/sync_schemas.py --check  # fail if the mirror drifts
"""

import argparse
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = REPO_ROOT / "src" / "portfolio_rebalancer" / "schemas"
MIRROR_DIR = REPO_ROOT / "schemas"
SCHEMA_SUFFIX = ".schema.json"


def _schema_files(directory: Path) -> list[Path]:
    """Return the schema files in ``directory`` in a stable order."""

    return sorted(directory.glob(f"*{SCHEMA_SUFFIX}"))


def _drifted_sources(sources: Sequence[Path]) -> list[str]:
    """Return the file names whose mirror copy is missing or differs."""

    drifted: list[str] = []
    for source in sources:
        target = MIRROR_DIR / source.name
        if not target.is_file() or target.read_bytes() != source.read_bytes():
            drifted.append(source.name)
    return drifted


def main(argv: Sequence[str] | None = None) -> int:
    """Synchronise the mirror, or report drift when ``--check`` is given."""

    parser = argparse.ArgumentParser(
        description=(
            "Copy the packaged JSON schemas into the repository-root review "
            "mirror. The packaged copies are authoritative."
        )
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare only; write nothing and exit non-zero on drift",
    )
    args = parser.parse_args(argv)

    sources = _schema_files(SOURCE_DIR)
    if not sources:
        sys.stderr.write(f"no schemas found in {SOURCE_DIR}\n")
        return 1

    drifted = _drifted_sources(sources)
    orphaned = sorted(
        path.name
        for path in _schema_files(MIRROR_DIR)
        if path.name not in {source.name for source in sources}
    )

    if args.check:
        for name in drifted:
            sys.stderr.write(f"drifted: schemas/{name}\n")
        for name in orphaned:
            sys.stderr.write(f"orphaned: schemas/{name}\n")
        if drifted or orphaned:
            return 1
        sys.stdout.write(f"{len(sources)} schemas match the packaged bundle\n")
        return 0

    MIRROR_DIR.mkdir(parents=True, exist_ok=True)
    for source in sources:
        if source.name in drifted:
            shutil.copyfile(source, MIRROR_DIR / source.name)
    for name in orphaned:
        (MIRROR_DIR / name).unlink()
        sys.stderr.write(f"removed orphaned schemas/{name}\n")

    sys.stdout.write(
        f"mirror updated: {len(sources)} packaged schemas, {len(drifted)} rewritten\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
