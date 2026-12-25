"""The commands and instructions given to agents must match what is enforced."""

from __future__ import annotations

import io
import json
import re
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

import check
import fix
from codecheck import guard

if TYPE_CHECKING:
    import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_every_component_check_of_the_factory_is_run() -> None:
    contract = (ROOT / ".factory/repo.yaml").read_text(encoding="utf-8")
    section = contract.partition("\nchecks:")[2].partition("\nprotected:")[0]
    assert set(re.findall(r"\bid: (\w+)", section)) == set(check.CHECKS) - {"guard"}


def test_agents_are_told_about_every_check() -> None:
    told = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert [name for name in check.CHECKS if f"`{name}`" not in told] == []


def test_both_instruction_files_say_the_same() -> None:
    assert (ROOT / "AGENTS.md").read_bytes() == (ROOT / "CLAUDE.md").read_bytes()


def test_builders_cannot_add_a_file_that_overrides_the_settings() -> None:
    contract = (ROOT / ".factory/repo.yaml").read_text(encoding="utf-8")
    section = contract.partition("\nprotected:")[2].partition("\nforbid_added:")[0]
    protected = set(re.findall(r'^  - "([^"]+)"', section, re.MULTILINE))
    assert {f"**/{name}" for name in guard.OVERRIDES} - protected == set()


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
