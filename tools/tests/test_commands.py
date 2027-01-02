"""The commands and instructions given to agents must match what is enforced."""

from __future__ import annotations

import ast
import io
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

import check
import fix
from codecheck import accept, guard

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[2]
ELSEWHERE = {"guard"}  # runs in its own workflow, because only that one reads the version on `main`
INCLUDED = {"acceptance": "tests"}  # CI runs the first as a part of the second
LATER = {
    "tools/codecheck/accept.py",  # runs `guard` in CI, where the labels are
    "tools/codecheck/deep.py",  # runs every night in its own workflow
    "tools/codecheck/plan.py",  # chooses the heavy CI jobs and local scope
}


def read(path: str) -> dict[Any, Any]:
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


def ci_commands() -> list[str]:
    """List every command that CI runs."""
    jobs = read(".github/workflows/ci.yml")["jobs"].values()
    return [step.get("run", "") for job in jobs for step in job["steps"]]


def program(name: str) -> str:
    """Find what tells the command of a check apart: its script, or the tool and subcommand."""
    command = check.CHECKS[name][0]
    if command[0] == sys.executable:
        return command[2]
    return " ".join(command[:2] if len(command) > 1 and command[1].isalpha() else command[:1])


def scripts() -> dict[str, ast.Module]:
    """Read every file of the checkers."""
    paths = sorted((ROOT / "tools/codecheck").rglob("*.py"))
    return {p.relative_to(ROOT).as_posix(): ast.parse(p.read_text(encoding="utf-8")) for p in paths}


def imports(tree: ast.Module) -> Iterator[str]:
    """List the checkers' own modules that a file imports."""
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "codecheck":
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module.removeprefix("codecheck.")


def runnable(tree: ast.Module) -> bool:
    return any(isinstance(node, ast.If) and "__main__" in ast.dump(node.test) for node in tree.body)


def test_ci_runs_every_check_without_a_job_of_its_own() -> None:
    job = read(".github/workflows/ci.yml")["jobs"]["static"]
    assert set(job) == {"name", "runs-on", "timeout-minutes", "steps"}
    step = next(
        s for s in job["steps"] if s.get("run") == "uv run python -P tools/check.py --static"
    )
    assert set(step) == {"name", "env", "run"}


def test_ci_plans_jobs() -> None:
    jobs = read(".github/workflows/ci.yml")["jobs"]
    assert "plan" in jobs
    assert "proof" in jobs
    assert any("tools/codecheck/plan.py" in s.get("run", "") for s in jobs["plan"]["steps"])
    assert any("tools/codecheck/proof.py" in s.get("run", "") for s in jobs["proof"]["steps"])


def test_deep_runs_every_night_in_its_own_workflow() -> None:
    workflow = read(".github/workflows/deep.yml")
    assert set(workflow[True]) == {"schedule", "workflow_dispatch"}  # YAML takes `on` for true
    assert workflow["permissions"] == {"contents": "read"}
    assert workflow["env"] == read(".github/workflows/ci.yml")["env"]
    job = workflow["jobs"]["deep"]
    shards = job["strategy"]["matrix"]["shard"]
    assert shards == list(range(1, len(shards) + 1))
    command = job["steps"][-1]["run"]
    assert "python -P tools/codecheck/deep.py" in command
    assert "--shard ${{ matrix.shard }}/${{ strategy.job-total }}" in command
    assert not [run for run in ci_commands() if "tools/codecheck/deep.py" in run]


@pytest.mark.parametrize("name", sorted(check.APART - ELSEWHERE))
def test_ci_runs_every_check_that_has_a_job_of_its_own(name: str) -> None:
    assert [command for command in ci_commands() if program(name) in command]


@pytest.mark.parametrize("failing", sorted(set(check.CHECKS) - check.APART))
def test_static_runs_every_other_check_and_reports_each(
    failing: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ran: set[str] = set()

    def run(name: str) -> tuple[bool, str]:
        ran.add(name)
        return name != failing, f"what {name} said"

    monkeypatch.setattr(check, "run", run)
    assert check.main(["--static"]) == 1
    assert ran == set(check.CHECKS) - {"guard", "acceptance", "tests", "proof", "strength"}
    printed = capsys.readouterr().out
    assert f"what {failing} said\n\nFAILED  {failing}\n" in printed
    assert printed.count("what ") == printed.count("FAILED") == 1
    assert printed.count("passed  ") == len(ran) - 1


def test_each_check_has_a_command_of_its_own_to_look_for() -> None:
    names = [name for name in check.CHECKS if name not in INCLUDED]
    assert len({program(name) for name in names}) == len(names)
    assert all(program(part) == program(whole) for part, whole in INCLUDED.items())


def test_the_guard_runs_in_its_own_workflow() -> None:
    assert {program(name) for name in ELSEWHERE} == {"tools/codecheck/guard.py"}
    assert "guard" in imports(scripts()["tools/codecheck/accept.py"])
    workflow = read(".github/workflows/guard.yml")
    assert workflow[True]["pull_request_target"]["branches"] == ["main", "release/**"]
    events = workflow[True]["pull_request_target"]["types"]  # YAML takes the key `on` for true
    assert set(events) == {"opened", "reopened", "synchronize", "labeled", "unlabeled"}
    assert workflow["concurrency"]["queue"] == "max"
    # GitHub refuses to take a label off a pull request with `issues: write` (tried on 2026-12-26).
    expected = {"contents": "read", "statuses": "write", "pull-requests": "write"}
    assert workflow["permissions"] == expected
    job = workflow["jobs"]["guard"]
    assert [step["with"]["ref"] for step in job["steps"] if "ref" in step.get("with", {})] == [
        "${{ github.base_ref }}"
    ]
    commands = [step.get("run", "") for step in job["steps"]]
    assert '-f context="$STATUS"' in commands[0]
    named = "github.base_ref == 'main' && 'guard' || format('guard ({0})', github.base_ref)"
    assert job["env"]["STATUS"] == f"${{{{ {named} }}}}"
    assert accept.title("guard", "main") == "guard"
    assert accept.title("guard", "release/1.0") == "guard (release/1.0)"
    assert "-f state=pending" in commands[0]
    assert "python -P tools/codecheck/accept.py" in commands[-1]


def test_the_documents_name_every_guard_and_its_label() -> None:
    told = (ROOT / "docs/checks/design.md").read_text(encoding="utf-8")
    assert [g.name for g in guard.GUARDS if f"| `{g.name}` | `{g.label}` |" not in told] == []


def test_ci_waits_for_every_job() -> None:
    jobs = read(".github/workflows/ci.yml")["jobs"]
    assert set(jobs["ci"]["needs"]) == set(jobs) - {"ci"}


def test_a_result_of_ci_says_for_which_branch_it_is() -> None:
    workflow = read(".github/workflows/ci.yml")
    assert workflow[True]["push"]["branches"] == ["main", "release/**"]
    branch = "github.base_ref || github.ref_name"
    assert workflow["jobs"]["ci"]["name"] == (
        f"${{{{ ({branch}) == 'main' && 'CI passed' || format('CI passed ({{0}})', {branch}) }}}}"
    )


def test_a_vulnerability_blocks_only_where_it_can_be_fixed() -> None:
    steps = read(".github/workflows/ci.yml")["jobs"]["audit"]["steps"]
    step = next(step for step in steps if "pip-audit" in step.get("run", ""))
    assert step["env"] == {"BRANCH": "${{ github.base_ref || github.ref_name }}"}
    lines = [line.strip() for line in step["run"].splitlines()]
    assert lines[2].endswith(" || {")
    assert lines[3] == '[[ "$BRANCH" == release/* ]] || exit 1'


def test_every_checker_is_run_or_used_by_one_that_is() -> None:
    found = scripts()
    run = {path for path, tree in found.items() if runnable(tree)}
    reached, waiting = set(run), list(run)
    while waiting:
        names = {f"tools/codecheck/{name}.py" for name in imports(found[waiting.pop()])}
        waiting += sorted((names & set(found)) - reached)
        reached |= names
    assert run - LATER == {program(name) for name in check.CHECKS} & set(found)
    assert set(found) - reached == set()


def test_every_checker_has_its_own_tests() -> None:
    names = [Path(path).name for path, tree in scripts().items() if runnable(tree)]
    without = [
        name
        for name in names
        if not (ROOT / f"tools/tests/test_{name}").is_file()
        or "def test_" not in (ROOT / f"tools/tests/test_{name}").read_text(encoding="utf-8")
    ]
    assert without == []


def test_no_package_has_its_own_settings_for_a_check() -> None:
    for path in sorted((ROOT / "packages").glob("*/pyproject.toml")):
        assert set(tomllib.loads(path.read_text(encoding="utf-8"))["tool"]) <= {"uv", "deptry"}


def test_agents_are_told_about_every_check() -> None:
    told = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert [name for name in check.CHECKS if f"`{name}`" not in told] == []


def test_claude_md_points_to_agents_md() -> None:
    assert (ROOT / "CLAUDE.md").read_text(encoding="utf-8") == "@AGENTS.md\n"


def test_guard_policy_is_present_in_pyproject_and_protected() -> None:
    files = {"pyproject.toml": (ROOT / "pyproject.toml").read_text(encoding="utf-8")}
    assert guard.policy(files, "approvers")
    assert guard.policy(files, "forbid_added")
    watched = set(guard.WATCHED)
    expected = {
        *guard.CONFIGURED,
        *guard.FLOWN,
        *guard.JUDGING,
        *guard.RECORDED,
        *guard.APPROVED,
        guard.WORDS,
        guard.SPELLING,
    }
    assert expected <= watched


def test_git_runs_the_hook() -> None:
    assert os.access(ROOT / ".githooks/pre-commit", os.X_OK)


def test_no_command_runs_hardware_tests_by_default() -> None:
    settings = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    options = settings["tool"]["pytest"]["addopts"]
    assert options[options.index("-m") + 1] == "not hardware"


def test_proofs_start_after_the_other_checks_have_finished(monkeypatch: pytest.MonkeyPatch) -> None:
    finished: list[str] = []

    def run(name: str) -> tuple[bool, str]:
        before = set(finished)
        finished.append(name)
        return name != "proof" or before == set(check.CHECKS) - {"proof"}, ""

    monkeypatch.setattr(check, "run", run)
    assert check.main(["--all"]) == 0


def test_static_never_falls_back_to_every_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(check, "APART", {"example"})
    monkeypatch.setattr(check, "CHECKS", {"example": [["no-such-tool"]]})
    assert check.main(["--static"]) == 0


@pytest.mark.parametrize("bad", [[sys.executable, "-c", "raise SystemExit(3)"], ["no-such-tool"]])
def test_a_check_fails_if_any_of_its_commands_does(
    bad: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    good = [sys.executable, "-c", "print('fine')"]
    monkeypatch.setitem(check.CHECKS, "lint", [good, bad, good])
    passed, printed = check.run("lint")
    assert not passed
    assert printed.count("fine") == 2


def test_the_command_itself_fails_when_a_check_does(tmp_path: Path) -> None:
    (tmp_path / "tools").mkdir()
    script = tmp_path / "tools/check.py"
    script.write_bytes((ROOT / "tools/check.py").read_bytes())
    command = [sys.executable, "-P", str(script), "rules"]
    assert subprocess.run(command, check=False, capture_output=True).returncode == 1
    (tmp_path / "tools/codecheck").mkdir()
    (tmp_path / "tools/codecheck/rules.py").write_text("", encoding="utf-8")
    assert subprocess.run(command, check=False, capture_output=True).returncode == 0


def test_a_note_is_shown_even_if_the_check_passes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    said = "0 problems\nnote: too wide\nnote: too heavy\n"

    def run(name: str) -> tuple[bool, str]:
        return name == "hardware", said

    monkeypatch.setattr(check, "run", run)
    assert check.main(["hardware"]) == 0
    printed = capsys.readouterr().out
    assert printed == "passed  hardware\n        note: too wide\n        note: too heavy\n"


def test_an_unknown_check_is_refused() -> None:
    assert check.main(["nonsense"]) == 2


def test_an_edit_is_formatted_but_keeps_an_unused_import(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "example.py"
    path.write_text("import os\nx = {  'a':1 }\n", encoding="utf-8")
    monkeypatch.setattr(fix, "ROOT", tmp_path)
    monkeypatch.setattr(
        "sys.stdin", io.StringIO(json.dumps({"tool_input": {"file_path": str(path)}}))
    )
    assert fix.main(["--edited"]) == 0
    assert path.read_text(encoding="utf-8") == 'import os\n\nx = {"a": 1}\n'


def test_a_file_outside_the_repository_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "example.py"
    path.write_text("x = {  'a':1 }\n", encoding="utf-8")
    monkeypatch.setattr(
        "sys.stdin", io.StringIO(json.dumps({"tool_input": {"file_path": str(path)}}))
    )
    assert fix.main(["--edited"]) == 0
    assert path.read_text(encoding="utf-8") == "x = {  'a':1 }\n"


def test_strength_streams_progress_and_keeps_the_summary(
    capsys: pytest.CaptureFixture[str],
) -> None:
    command = [sys.executable, "-c", "print('strength: baseline'); print('note: totals')"]
    assert check.run("strength", [command]) == (True, "note: totals\n")
    assert capsys.readouterr().out == "strength: baseline\n"


def test_strength_divides_the_work_across_the_whole_matrix() -> None:
    jobs = read(".github/workflows/ci.yml")["jobs"]
    job = jobs["strength"]
    shards = job["strategy"]["matrix"]["shard"]
    assert shards == list(range(1, len(shards) + 1))
    command = job["steps"][-1]["run"]
    assert "--shard ${{ matrix.shard }}/${{ strategy.job-total }}" in command
    assert "--jobs 4" in command
    assert "strength" in jobs["ci"]["needs"]
