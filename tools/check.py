"""Run the checks that every change must pass, side by side, and show what failed.

    uv run tools/check.py            Run all of them.
    uv run tools/check.py rules      Run only the ones named.

The factory (.factory/repo.yaml) and CI (.github/workflows/) run the same checks. Only `guard` does
not run in the factory, which has no older version to compare with.
"""

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CHECKS: dict[str, list[list[str]]] = {
    "lint": [["ruff", "check"]],
    "format": [["ruff", "format", "--check"]],
    "types": [["pyrefly", "check"]],
    "rules": [[sys.executable, "-P", "tools/codecheck/rules.py"]],
    "specs": [[sys.executable, "-P", "tools/codecheck/specs.py"]],
    "guard": [[sys.executable, "-P", "tools/codecheck/guard.py"]],
    "imports": [["lint-imports"]],
    "dependencies": [
        ["deptry", f"{package}/src", "--config", f"{package}/pyproject.toml"]
        for package in sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob("packages/*"))
    ],
    "spelling": [["codespell"]],
    "acceptance": [["pytest", "-q", "tests/acceptance"]],
    "proof": [[sys.executable, "-P", "tools/codecheck/proof.py"]],
    "tests": [["pytest", "-q", "--cov", "-n", "auto"]],
    "strength": [
        [sys.executable, "-P", "tools/codecheck/strength.py", "--since", "origin/main"],
    ],
}
REPORTED = {"strength"}  # what these find is shown, but does not fail the run yet


def run(name: str) -> tuple[bool, str]:
    """Run one check; return whether it passed and what it printed."""
    passed, printed = True, ""
    for command in CHECKS[name]:
        done = subprocess.run(
            command,
            cwd=ROOT,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        passed = passed and done.returncode == 0
        printed += done.stdout
    return passed, printed


def main(names: list[str]) -> int:
    """Run the named checks, or all of them, and return the exit code."""
    unknown = [name for name in names if name not in CHECKS]
    if unknown:
        print(f"unknown: {', '.join(unknown)}. Choose from: {', '.join(CHECKS)}")
        return 2
    chosen = names or list(CHECKS)
    with ThreadPoolExecutor() as pool:
        results = dict(zip(chosen, pool.map(run, chosen), strict=True))
    failed = [name for name, (passed, _) in results.items() if not passed]
    for name in failed:
        print(f"--- {name} ---\n{results[name][1].strip()}\n")
    for name in chosen:
        state = "REPORT" if name in REPORTED else "FAILED"
        print(f"{state if name in failed else 'passed'}  {name}")
    return 1 if set(failed) - REPORTED else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
