"""Tests for the reminder of `pact-graph`."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "remind.py"
CODE = "class LinkEnd:\n    def send_part(self) -> None: ...\n\n\ndef judge() -> None: ...\n"


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """Make a repository with some code, and a `pact-graph` to find."""
    (tmp_path / "code.py").write_text(CODE, encoding="utf-8")
    (tmp_path / "inner").mkdir()
    command = tmp_path / "bin" / "pact-graph"
    command.parent.mkdir()
    command.write_text("#!/bin/sh\n", encoding="utf-8")
    command.chmod(0o755)
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "code.py"], cwd=tmp_path, check=True)
    return tmp_path


def remind(checkout: Path, given: dict[str, str], path: str | None = None) -> str:
    """Run the hook in a directory below the root, and return what it tells Claude."""
    done = subprocess.run(
        [sys.executable, str(SCRIPT)],
        input=json.dumps({"tool_input": given, "cwd": str(checkout / "inner")}),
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
        (r'git grep -nE "def judge\(|LinkEnd\("', ["explore judge", "callers LinkEnd"]),
        (r'grep -rn "send_part\|missing_name" .', ["callers send_part"]),
        ("ls\ngrep -rn send_part . ; grep -n LinkEnd x", ["callers send_part", "callers LinkEnd"]),
    ],
)
def test_a_search_for_code_gets_the_lookup(
    checkout: Path, command: str, lookups: list[str]
) -> None:
    text = remind(checkout, {"command": command})
    assert all(f"`pact-graph {lookup}`" in text for lookup in lookups)
    assert text.count("`pact-graph ") == len(lookups)


def test_the_search_tool_gets_it_too(checkout: Path) -> None:
    assert "`pact-graph explore judge`" in remind(checkout, {"pattern": r"def judge\("})


@pytest.mark.parametrize(
    "command",
    [
        "ls",
        "git log | grep send_part",
        "grep -rn judge docs",
        'grep -rn "def other_name" .',
        'grep -n "def " code.py',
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
