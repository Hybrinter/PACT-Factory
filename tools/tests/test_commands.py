"""The commands and instructions given to agents must match what is enforced."""

from __future__ import annotations

import ast
import io
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import yaml

import check
import fix
from codecheck import guard

if TYPE_CHECKING:
    from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[2]
ELSEWHERE = {"guard"}  # runs in its own workflow, because only that one reads the version on `main`
INCLUDED = {"acceptance": "tests"}  # CI runs the first as a part of the second
LATER = {"tools/codecheck/deep.py"}  # runs on finished features and at night, not on each change


def read(path: str) -> dict[str, Any]:
    return yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))


def factory_checks() -> dict[str, str]:
    """Find what the factory runs on every component."""
    checks = read(".factory/repo.yaml")["checks"]
    return {c["id"]: c["run"] for c in checks if c.get("stage", "component") == "component"}


def ci_commands() -> str:
    """Join every command that CI runs."""
    jobs = read(".github/workflows/ci.yml")["jobs"].values()
    return "\n".join(step.get("run", "") for job in jobs for step in job["steps"])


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


def test_every_component_check_of_the_factory_is_run() -> None:
    assert set(factory_checks()) == set(check.CHECKS) - ELSEWHERE


@pytest.mark.parametrize("name", sorted(set(check.CHECKS) - ELSEWHERE))
def test_the_factory_and_ci_run_every_check(name: str) -> None:
    assert program(name) in factory_checks()[name]
    assert program(name) in ci_commands()


def test_each_check_has_a_command_of_its_own_to_look_for() -> None:
    names = [name for name in check.CHECKS if name not in INCLUDED]
    assert len({program(name) for name in names}) == len(names)
    assert all(program(part) == program(whole) for part, whole in INCLUDED.items())


def test_the_guard_runs_in_its_own_workflow() -> None:
    workflow = (ROOT / ".github/workflows/guard.yml").read_text(encoding="utf-8")
    assert {program(name) for name in ELSEWHERE} == {"tools/codecheck/guard.py"}
    assert "tools/codecheck/guard.py" in workflow


def test_ci_waits_for_every_job() -> None:
    jobs = read(".github/workflows/ci.yml")["jobs"]
    assert set(jobs["ci"]["needs"]) == set(jobs) - {"ci"}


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


def test_both_instruction_files_say_the_same() -> None:
    assert (ROOT / "AGENTS.md").read_bytes() == (ROOT / "CLAUDE.md").read_bytes()


def test_builders_cannot_add_a_file_that_overrides_the_settings() -> None:
    protected = set(read(".factory/repo.yaml")["protected"])
    assert {f"**/{name}" for name in guard.OVERRIDES} - protected == set()


def test_git_runs_the_hook() -> None:
    listed = subprocess.check_output(
        ["git", "ls-files", "--stage", ".githooks/pre-commit"], cwd=ROOT, text=True
    )
    assert listed.startswith("100755 ")


def test_no_command_runs_hardware_tests_by_default() -> None:
    settings = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    options = settings["tool"]["pytest"]["addopts"]
    assert options[options.index("-m") + 1] == "not hardware"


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
