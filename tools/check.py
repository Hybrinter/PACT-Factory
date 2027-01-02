"""Run the checks that every change must pass, side by side, and show what failed.

    uv run tools/check.py            Run the checks that this branch's diff needs (full on clean
                                     main or shared/tooling changes).
    uv run tools/check.py --all      Run every check unconditionally.
    uv run tools/check.py rules      Run only the ones named.
    uv run tools/check.py --static   Run all fast checks without a CI job of their own.

CI (.github/workflows/ci.yml) uses `--static` and the shared planner (`tools/codecheck/plan.py`),
so a static check added here runs in CI without an edit of the workflow.
"""

import importlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import cast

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
    "workflows": [
        [
            *("zizmor", "--offline", "--no-progress", "--min-severity", "medium"),
            *("--config", ".github/zizmor.yml", ".github/workflows"),
        ]
    ],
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
APART = {"guard", "acceptance", "tests", "proof", "strength"}
# This runs the code it checks, so it waits until the others have read the files.
AFTERWARDS = {"proof"}
# A line that begins like this is shown even if the check passes.
NOTE = "note: "


def run(name: str, commands: list[list[str]] | None = None) -> tuple[bool, str]:
    """Run one check; return whether it passed and what it printed."""
    passed, printed = True, ""
    for command in commands if commands is not None else CHECKS[name]:
        try:
            with subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            ) as done:
                lines: list[str] = []
                for line in done.stdout or ():
                    if name == "strength" and line.startswith("strength: "):
                        print(line, end="", flush=True)
                    else:
                        lines.append(line)
        except OSError as error:
            passed, printed = False, f"{printed}{command[0]} did not start: {error}\n"
            continue
        passed = passed and done.returncode == 0
        printed += "".join(lines)
    return passed, printed


def selected(names: list[str]) -> tuple[list[str], dict[str, list[list[str]]], str]:
    """Choose which checks to run and any scoped commands, plus an optional plan banner."""
    static = [name for name in CHECKS if name not in APART]
    if names == ["--static"]:
        return static, {}, ""
    if names == ["--all"]:
        return list(CHECKS), {}, ""
    if names:
        return names, {}, ""
    sys.path.append(str(Path(__file__).resolve().parent))
    planner = importlib.import_module("codecheck.plan")
    chosen_plan = planner.for_repo(ROOT)
    if chosen_plan.mode == "full":
        return list(CHECKS), {}, ""
    checks = [*static, "guard"]
    overrides: dict[str, list[list[str]]] = {}
    if chosen_plan.tests:
        invariants = cast(
            "tuple[str, ...]",
            planner.REPO_INVARIANTS if chosen_plan.mode == "code" else planner.CONFIG_INVARIANTS,
        )
        checks.append("tests")
        overrides["tests"] = [
            ["pytest", "-q", "--cov", "-n", WORKERS, "packages", "tests", *invariants]
        ]
    if chosen_plan.proof:
        checks += ["acceptance", "proof"]
    if chosen_plan.strength:
        checks.append("strength")
    banner = f"plan={chosen_plan.mode}: {chosen_plan.reason} (use --all for full suite)"
    return checks, overrides, banner


def main(names: list[str]) -> int:
    """Run the named checks, or the planned checks for this branch, and return the exit code."""
    chosen, overrides, banner = selected(names)
    unknown = [name for name in chosen if name not in CHECKS]
    if unknown:
        print(f"unknown: {', '.join(unknown)}. Choose from: {', '.join(CHECKS)}")
        return 2
    if banner:
        print(banner, flush=True)
    failed: list[str] = []
    for late in (False, True):
        with ThreadPoolExecutor() as pool:
            running = {
                pool.submit(run, n, overrides[n]) if n in overrides else pool.submit(run, n): n
                for n in chosen
                if (n in AFTERWARDS) == late
            }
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
