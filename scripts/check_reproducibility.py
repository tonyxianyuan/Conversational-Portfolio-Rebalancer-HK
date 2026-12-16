"""Reproducibility check: fresh environment, locked install, full check suite.

The script creates a throwaway virtual environment outside the repository,
installs the exact dependency set recorded in ``uv.lock`` with
``uv sync --locked``, and then runs the complete check suite with that
environment's interpreter: ``uv pip check``, Ruff, mypy strict, and pytest.

The repository's own ``.venv`` is never touched (``UV_PROJECT_ENVIRONMENT``
points at the temporary directory), so a developer can run this while working.
The first failing stage exits non-zero and names itself.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCKFILE = ROOT / "uv.lock"


def _venv_python(venv: Path) -> Path:
    if os.name == "nt":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python"


def _run(stage: str, command: list[str], *, env: dict[str, str] | None = None) -> None:
    print(f"[reproducibility] {stage}: {' '.join(command)}", flush=True)
    completed = subprocess.run(command, cwd=ROOT, env=env, check=False)
    if completed.returncode != 0:
        raise SystemExit(
            f"[reproducibility] stage failed: {stage} (exit {completed.returncode})"
        )


def main() -> int:
    if not LOCKFILE.exists():
        raise SystemExit(f"[reproducibility] missing lockfile: {LOCKFILE}")
    uv = shutil.which("uv")
    if uv is None:
        raise SystemExit("[reproducibility] the 'uv' executable is not on PATH")

    with tempfile.TemporaryDirectory(prefix="portfolio-rebalancer-repro-") as temp:
        venv = Path(temp) / "venv"
        env = dict(os.environ)
        env["UV_PROJECT_ENVIRONMENT"] = str(venv)

        _run("locked install", [uv, "sync", "--locked", "--no-progress"], env=env)
        python = _venv_python(venv)
        if not python.exists():
            raise SystemExit(
                f"[reproducibility] no interpreter at {python} after locked install"
            )

        _run(
            "dependency check",
            [uv, "pip", "check", "--python", str(python)],
        )
        _run(
            "ruff",
            [str(python), "-m", "ruff", "check", "src", "tests", "scripts"],
        )
        _run("mypy", [str(python), "-m", "mypy", "src", "tests"])
        _run("pytest", [str(python), "-m", "pytest"])

    print(
        "[reproducibility] all stages passed in a fresh locked environment",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
