"""Choose which heavy checks a change needs, for both local runs and CI.

    python -P tools/codecheck/plan.py [--since COMMIT] [--target BRANCH] [--event EVENT]
                                      [--github-output]

Every change always runs the fast static checks (`tools/check.py --static`). Heavy jobs are
skipped only when every changed path falls inside a proven conservative allowlist:

- `metadata`: docs (except `docs/checks/design.md`), `hardware/*.toml`, `README.md`, `LICENSE`.
  No test in `packages/`, `tests/` or `tools/tests/` reads these files directly; the static checks
  (`decisions`, `hardware`, `settings`, `vocabulary`, `cui`, `spelling`) validate them completely.
- `config`: `config/books/*.json` (optionally alongside `metadata`). Live tests in `packages/` and
  `tools/tests/` read these books, so Ubuntu x86 tests and repo invariants run while ARM tests,
  proofs, strength, packaging and audit are skipped.
- `code`: `packages/*/src/**`, `packages/*/tests/**` and `tests/**` (optionally alongside
  `metadata` or `config`). CI runs Ubuntu x86 and ARM tests, proofs, strength, packaging and
  audit; local `tools/check.py` skips only isolated checker unit tests while keeping live
  repo-invariant tests.
- `full`: everything else, unknown/empty diffs, `release/*` branches, `push`, `schedule` and
  `workflow_dispatch`.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

# `python -P` leaves out this file's own directory, so that nothing there can hide a library.
sys.path.append(str(Path(__file__).resolve().parents[1]))

from codecheck import scope

# Files validated completely by always-on static checks, read directly by no Python test.
METADATA_ONLY = (
    "docs/decisions/*.toml",
    "docs/vocabulary.toml",
    "docs/spelling.txt",
    "docs/design.md",
    "docs/tracking/**",
    "hardware/payload.toml",
    "hardware/carrier.toml",
    "hardware/facility.toml",
    "README.md",
    "LICENSE",
)
# Settings books read by live package tests and repo-invariant tests, not by proofs or audit.
CONFIG_ONLY = (
    "config/books/fixed_values.json",
    "config/books/flight_settings.json",
    "config/books/ground_settings.json",
    "config/books/training_settings.json",
)
# Production code and package/acceptance tests (excludes pyproject.toml and tools/).
CODE_ONLY = (
    "packages/*/src/**",
    "packages/*/tests/**",
    "tests/**",
)
# Tests inside tools/tests/ that inspect live packages/, config/ or repo structure.
REPO_INVARIANTS = (
    "tools/tests/test_books.py",
    "tools/tests/test_flight_ready.py",
    "tools/tests/test_packages.py",
    "tools/tests/test_siblings.py",
)
CONFIG_INVARIANTS = (
    "tools/tests/test_books.py",
    "tools/tests/test_flight_ready.py",
)


@dataclass(frozen=True)
class Plan:
    """Which heavy checks to run for a change, and why."""

    mode: str
    tests: bool
    tool_tests: bool
    arm: bool
    proof: bool
    strength: bool
    package: bool
    audit: bool
    deep: bool
    reason: str

    def github_outputs(self) -> list[str]:
        """Format plan flags as `key=value` lines for `$GITHUB_OUTPUT`."""
        flags = (
            ("mode", self.mode),
            ("tests", self.tests),
            ("tool_tests", self.tool_tests),
            ("arm", self.arm),
            ("proof", self.proof),
            ("strength", self.strength),
            ("package", self.package),
            ("audit", self.audit),
            ("deep", self.deep),
            ("reason", self.reason),
        )
        return [
            f"{key}={str(value).lower() if isinstance(value, bool) else value}"
            for key, value in flags
        ]


def full_plan(reason: str, *, strength: bool = True, deep: bool = False) -> Plan:
    """Return a plan that runs every heavy check (with optional push/schedule flags)."""
    return Plan(
        mode="full",
        tests=True,
        tool_tests=True,
        arm=True,
        proof=True,
        strength=strength,
        package=True,
        audit=True,
        deep=deep,
        reason=reason,
    )


def choose(changed: set[str] | None, *, target: str = "main", event: str = "pull_request") -> Plan:
    """Choose the conservative check plan for a set of changed paths."""
    if event in {"schedule", "workflow_dispatch"}:
        chosen = full_plan(f"{event} runs the full suite and deep randomized tests", deep=True)
    elif event == "push":
        chosen = full_plan(
            "push runs the full suite without strength (daily runs strength)", strength=False
        )
    elif target.startswith("release/"):
        chosen = full_plan(f"release branch `{target}` always runs the full suite")
    elif not changed:
        chosen = full_plan("no changed-file scope available; running the full suite")
    elif all(scope.is_any(path, METADATA_ONLY) for path in changed):
        chosen = Plan(
            mode="metadata",
            tests=False,
            tool_tests=False,
            arm=False,
            proof=False,
            strength=False,
            package=False,
            audit=False,
            deep=False,
            reason="only docs/hardware metadata changed; static checks validate every link",
        )
    elif all(scope.is_any(path, (*METADATA_ONLY, *CONFIG_ONLY)) for path in changed):
        chosen = Plan(
            mode="config",
            tests=True,
            tool_tests=False,
            arm=False,
            proof=False,
            strength=False,
            package=False,
            audit=False,
            deep=False,
            reason="only settings books/metadata changed; running live config tests on Ubuntu",
        )
    elif all(scope.is_any(path, (*METADATA_ONLY, *CONFIG_ONLY, *CODE_ONLY)) for path in changed):
        chosen = Plan(
            mode="code",
            tests=True,
            tool_tests=False,
            arm=True,
            proof=True,
            strength=True,
            package=True,
            audit=True,
            deep=False,
            reason="only packages/tests/config/metadata changed; skipping isolated checker tests",
        )
    else:
        chosen = full_plan("tooling, configuration or shared files changed; running the full suite")
    return chosen


def for_repo(
    root: Path, *, since: str = scope.NEAREST, target: str = "", event: str = "pull_request"
) -> Plan:
    """Inspect a repository's diff against `since` and choose its check plan."""
    if event != "pull_request":
        return choose(None, target=target, event=event)
    resolved_target = target
    if not resolved_target and since == scope.NEAREST:
        try:
            resolved_target = scope.nearest(root).removeprefix("origin/")
        except (FileNotFoundError, OSError, ValueError):
            resolved_target = "main"
    changed = scope.changed_since(root, since) if since else None
    return choose(changed, target=resolved_target or "main", event=event)


def main(arguments: list[str]) -> int:
    """Print the chosen plan, either for humans or for `$GITHUB_OUTPUT`."""
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--since", default=scope.NEAREST)
    parser.add_argument("--target", default="")
    parser.add_argument("--event", default="pull_request")
    parser.add_argument("--github-output", action="store_true")
    given = parser.parse_args(arguments)
    chosen = for_repo(
        Path(given.root).resolve(),
        since=given.since,
        target=given.target,
        event=given.event,
    )
    if given.github_output:
        print("\n".join(chosen.github_outputs()))
    else:
        print(f"plan={chosen.mode}: {chosen.reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
