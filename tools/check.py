"""Run the checks that every change must pass, side by side, and show what failed.

    uv run tools/check.py            Run all of them.
    uv run tools/check.py rules      Run only the ones named.
    uv run tools/check.py --static   Run all except those with a CI job of their own.

The factory (.factory/repo.yaml) and CI (.github/workflows/) run the same checks. Only `guard` does
not run in the factory, which has no older version to compare with. CI uses `--static`, so a check
that is added here runs there without an edit of the workflow.
"""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKERS = str(min(os.cpu_count() or 2, 6))

CHECKS: dict[str, list[list[str]]] = {
    "lint": [["ruff", "check"]],
    "format": [["ruff", "format", "--check"]],
    "types": [["pyrefly", "check"]],
    "vocabulary": [[sys.executable, "-P", "tools/codecheck/vocabulary.py"]],
    "rules": [[sys.executable, "-P", "tools/codecheck/rules.py"]],
    "specs": [[sys.executable, "-P", "tools/codecheck/specs.py"]],
    "guard": [[sys.executable, "-P", "tools/codecheck/guard.py", "--report"]],
    "decisions": [[sys.executable, "-P", "tools/codecheck/decisions.py"]],
    "settings": [[sys.executable, "-P", "tools/codecheck/books.py"]],
    "hardware": [[sys.executable, "-P", "tools/codecheck/hardware.py"]],
    "imports": [["lint-imports"]],
    "dependencies": [
        ["deptry", f"{package}/src", "--config", f"{package}/pyproject.toml"]
        for package in sorted(
            p.relative_to(ROOT).as_posix() for p in ROOT.glob("packages/*") if p.is_dir()
        )
    ],
    "spelling": [["codespell"]],
    "cui": [[sys.executable, "-P", "tools/codecheck/cui.py"]],
    "acceptance": [["pytest", "-q", "tests/acceptance"]],
    "proof": [[sys.executable, "-P", "tools/codecheck/proof.py", "--jobs", "4"]],
    "tests": [["pytest", "-q", "--cov", "-n", WORKERS]],
    "strength": [
        [sys.executable, "-P", "tools/codecheck/strength.py", "--since", "nearest"],
    ],
}

# CI runs these in jobs of their own: on several machines, against another
# commit, or for much longer.
APART = {"guard", "acceptance", "tests", "strength"}
# This runs the code it checks, so it waits until the others have read the files.
AFTERWARDS = {"proof"}
# A line that begins like this is shown even if the check passes.
NOTE = "note: "


def run(name: str) -> tuple[bool, str]:
    """Run one check; return whether it passed and what it printed."""
    passed, printed = True, ""
    for command in CHECKS[name]:
        try:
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
        except OSError as error:
            passed, printed = False, f"{printed}{command[0]} did not start: {error}\n"
            continue
        passed = passed and done.returncode == 0
        printed += done.stdout
    return passed, printed


def main(names: list[str]) -> int:
    """Run the named checks, or all of them, and return the exit code."""
    static = [name for name in CHECKS if name not in APART]
    chosen = static if names == ["--static"] else names or list(CHECKS)
    unknown = [name for name in chosen if name not in CHECKS]
    if unknown:
        print(f"unknown: {', '.join(unknown)}. Choose from: {', '.join(CHECKS)}")
        return 2
    failed: list[str] = []
    for late in (False, True):
        with ThreadPoolExecutor() as pool:
            running = {pool.submit(run, n): n for n in chosen if (n in AFTERWARDS) == late}
            for done in as_completed(running):
                name, (passed, printed) = running[done], done.result()
                if not passed:
                    failed.append(name)
                    print(f"--- {name} ---\n{printed.strip()}\n")
                print(f"{'passed' if passed else 'FAILED'}  {name}", flush=True)
                if passed:
                    notes = [line for line in printed.splitlines() if line.startswith(NOTE)]
                    print("".join(f"        {line}\n" for line in notes), end="", flush=True)
    if failed:
        print(f"\nfailed: {', '.join(sorted(failed))}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
