"""Tests for the reminder of `pact-graph`."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "remind.py"
CODE = (
    "LIMIT_STEPS = 12\n"
    "type PixelRow = tuple[int, int]\n"
    "\n"
    "class Outlet:\n"
    "    pass\n"
    "\n"
    "class LinkEnd:\n"
    "    def send_part(self) -> None: ...\n"
    "\n"
    "\n"
    "def judge() -> None: ...\n"
)


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """Make a repository with some code, and a `pact-graph` to find."""
    (tmp_path / "code.py").write_text(CODE, encoding="utf-8")
    (tmp_path / "other.py").write_text("def extra() -> None: ...\n", encoding="utf-8")
    (tmp_path / "inner").mkdir()
    command = tmp_path / "bin" / "pact-graph"
    command.parent.mkdir()
    command.write_text("#!/bin/sh\n", encoding="utf-8")
    command.chmod(0o755)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "code.py", "other.py"], cwd=tmp_path, check=True)
    return tmp_path


def remind(
    checkout: Path,
    given: dict[str, str],
    path: str | None = None,
    cwd: Path | None = None,
) -> str:
    """Run the hook in a directory below the root, and return what it tells Claude."""
    done = subprocess.run(
        [sys.executable, str(SCRIPT)],
        input=json.dumps({"tool_input": given, "cwd": str(cwd or (checkout / "inner"))}),
        env={**os.environ, "PATH": path or f"{checkout / 'bin'}{os.pathsep}{os.environ['PATH']}"},
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if not done.stdout:
        return ""
    answer = json.loads(done.stdout)["hookSpecificOutput"]
    assert answer["hookEventName"] == "PreToolUse"
    assert set(answer) == {"hookEventName", "additionalContext"}
    return answer["additionalContext"]


@pytest.mark.parametrize(
    ("command", "lookups"),
    [
        ('grep -rn "def judge" -A32 code.py', ["explore judge"]),
        (r'cd x && grep -n -A 5 "^\s*def judge\b" code.py | head', ["explore judge"]),
        ("rg 'class LinkEnd:'", ["explore LinkEnd"]),
        ("rg -t py 'type PixelRow'", ["explore PixelRow"]),
        ('rg -g "*.py" LIMIT_STEPS', ["explore LIMIT_STEPS"]),
        ("grep -rn -e send_part -e LinkEnd .", ["callers send_part LinkEnd"]),
        (r'git grep -nE "def judge\(|LinkEnd\("', ["explore judge", "callers LinkEnd"]),
        (r'grep -rn "Outlet\|judge(" .', ["callers Outlet judge"]),
        (r'grep -rn "send_part\|missing_name" .', ["callers send_part"]),
        ('grep -rn "judge" ../code.py', ["callers judge"]),
        ("ls\ngrep -rn send_part . ; grep -n LinkEnd x", ["callers send_part LinkEnd"]),
        ('grep -n "def " ../code.py', ["outline code.py"]),
        ("cat ../code.py ../other.py", ["outline code.py other.py"]),
        ("cat ../*.py", ["outline ."]),
    ],
)
def test_a_search_for_code_gets_the_lookup(
    checkout: Path, command: str, lookups: list[str]
) -> None:
    text = remind(checkout, {"command": command})
    assert all(f"`pact-graph {lookup}`" in text for lookup in lookups)
    assert text.count("`pact-graph ") == len(lookups)


def test_cd_into_another_checkout_uses_that_checkout(checkout: Path, tmp_path: Path) -> None:
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    (sibling / "fresh.py").write_text("def air_column() -> None: ...\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=sibling, check=True)
    text = remind(checkout, {"command": f'cd {sibling} && grep -rn "air_column" .'})
    assert "`pact-graph callers air_column`" in text


def test_git_dash_c_uses_target_checkout(checkout: Path, tmp_path: Path) -> None:
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    (sibling / "fresh.py").write_text("def read_air() -> None: ...\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=sibling, check=True)
    subprocess.run(["git", "add", "fresh.py"], cwd=sibling, check=True)
    text = remind(checkout, {"command": f'git -C {sibling} grep -n "read_air"'})
    assert "`pact-graph callers read_air`" in text


def test_untracked_python_files_are_found(checkout: Path) -> None:
    (checkout / "draft.py").write_text("def fresh_symbol() -> None: ...\n", encoding="utf-8")
    assert "`pact-graph callers fresh_symbol`" in remind(
        checkout, {"command": "grep -rn fresh_symbol ."}
    )


def test_the_search_tool_gets_it_too(checkout: Path) -> None:
    assert "`pact-graph explore judge`" in remind(checkout, {"pattern": r"def judge\("})
    assert "`pact-graph outline code.py`" in remind(
        checkout, {"pattern": "def ", "path": "../code.py"}
    )
    assert remind(checkout, {"pattern": "Outlet", "path": "docs/design.md"}) == ""


@pytest.mark.parametrize(
    "command",
    [
        "ls",
        "git log | grep send_part",
        "grep -rn judge docs",
        "grep -rn Outlet docs/design.md",
        'grep -rn "def other_name" .',
        'grep -n "def " docs/design.md',
        "cat ../code.py",
        "pact-graph explore send_part",
        "grep 'send_part",
        "grep -n",
        "grep -c | cat send_part",
    ],
)
def test_any_other_command_gets_nothing(checkout: Path, command: str) -> None:
    assert remind(checkout, {"command": command}) == ""


def test_without_pact_graph_there_is_no_reminder(checkout: Path, tmp_path: Path) -> None:
    assert remind(checkout, {"command": 'grep "def judge" code.py'}, str(tmp_path / "none")) == ""


def test_outside_a_repository_there_is_no_reminder(checkout: Path) -> None:
    (checkout / ".git").rename(checkout / "gone")
    assert remind(checkout, {"command": 'grep "def judge" code.py'}) == ""


def test_missing_cwd_does_not_fail(checkout: Path, tmp_path: Path) -> None:
    assert remind(checkout, {"command": 'grep "def judge" code.py'}, cwd=tmp_path / "missing") == ""
