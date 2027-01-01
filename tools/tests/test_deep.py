"""Tests for the run with many random inputs."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "codecheck" / "deep.py"
SETTINGS = """
[tool.pytest]
strict = true
filterwarnings = ["error"]
markers = ["hardware: needs a device"]
"""
RECORDS = """
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

SEEN = Path(__file__).with_name("seen.txt")


@given(st.integers())
def test_record(x: int) -> None:
    with SEEN.open("a") as file:
        file.write(f"{x}\\n")
"""
RARE = """
from hypothesis import given
from hypothesis import strategies as st


@given(st.integers(0, 999))
def test_rare(x: int) -> None:
    assert x != 567
"""
CAPPED = """
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

SEEN = Path(__file__).with_name("seen.txt")


@pytest.mark.parametrize("name", ["a", "b"])
@settings(max_examples=15)
@given(x=st.integers())
def test_capped(name: str, x: int) -> None:
    with SEEN.open("a") as file:
        file.write(f"{name}\\n")
"""
MANY = """
import pytest
from pathlib import Path


@pytest.mark.parametrize("number", range(7))
def test_number(number: int) -> None:
    with Path(__file__).with_name("seen.txt").open("a") as file:
        file.write(f"{number}\\n")
"""


def deep(root: Path, tests: str, *options: str) -> tuple[int, str]:
    """Run the command with `CI` set, as GitHub Actions does."""
    (root / "test_it.py").write_text(tests, encoding="utf-8")
    (root / "pyproject.toml").write_text(SETTINGS, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-P", str(SCRIPT), str(root), "--jobs", "1", *options],
        env={**os.environ, "CI": "1"},
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
    )
    return done.returncode, done.stdout


def inputs(root: Path, *options: str) -> list[str]:
    """Run a test that records what it is given."""
    seen = root / "seen.txt"
    seen.unlink(missing_ok=True)
    code, printed = deep(root, RECORDS, *options)
    assert code == 0, printed
    return seen.read_text(encoding="utf-8").split()


def test_a_seed_repeats_a_run_and_another_does_not(tmp_path: Path) -> None:
    first = inputs(tmp_path, "--examples", "300", "--seed", "1")
    assert len(first) == 300
    assert inputs(tmp_path, "--examples", "300", "--seed", "1") == first
    assert inputs(tmp_path, "--examples", "300", "--seed", "2") != first


def test_inputs_are_new_without_a_seed(tmp_path: Path) -> None:
    assert inputs(tmp_path) != inputs(tmp_path)


def test_a_rare_fault_is_found_and_can_be_repeated(tmp_path: Path) -> None:
    code, printed = deep(tmp_path, RARE, "--examples", "20000", "--seed", "3")
    assert code == 1
    assert "x=567" in printed
    assert printed.strip().endswith("--examples 20000 --shard 1/1 --seed 3")


@pytest.mark.parametrize("tests", ["", "def test_wrong() -> None:\n    assert False\n"])
def test_no_tests_or_a_failing_test_is_a_failure(tmp_path: Path, tests: str) -> None:
    assert deep(tmp_path, tests)[0] != 0


def test_a_limit_of_a_test_grows_as_much_as_the_others(tmp_path: Path) -> None:
    code, printed = deep(tmp_path, CAPPED, "--examples", "300")
    assert code == 0, printed
    tried = (tmp_path / "seen.txt").read_text(encoding="utf-8").split()
    assert (tried.count("a"), tried.count("b")) == (45, 45)


def test_the_shards_together_run_every_test_once(tmp_path: Path) -> None:
    seen = tmp_path / "seen.txt"
    for place in (1, 2, 3):
        before = len(seen.read_text(encoding="utf-8").split()) if seen.exists() else 0
        code, printed = deep(tmp_path, MANY, "--shard", f"{place}/3", "--seed", str(place))
        assert code == 0, printed
        assert len(seen.read_text(encoding="utf-8").split()) - before in {2, 3}
    assert sorted(seen.read_text(encoding="utf-8").split()) == [str(n) for n in range(7)]
