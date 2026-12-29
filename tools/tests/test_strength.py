"""Good tests must pass, and tests that prove little must be found out."""

import os
import re
import subprocess
import sys
from enum import Enum
from pathlib import Path

import pytest

from codecheck import worker

TOOL = Path(__file__).resolve().parents[1] / "codecheck/strength.py"
EXAMPLES = Path(__file__).parent / "examples"
IMPORTS = """
from hypothesis import given
from hypothesis import strategies as st

from pact.demo import module
"""
UNITS = """
from typing import NewType

type Unitless = float
Seconds = NewType("Seconds", float)
"""
DOUBLE = "def double(x: int) -> int:\n    return x * 2\n"
TESTED = """
@given(st.integers())
def test_double(x: int) -> None:
    assert module.double(x) == x + x
"""


def judge(root: Path, module: str, tests: str, *options: str) -> tuple[int, str]:
    """Judge one module and its tests; return the exit code and what was printed."""
    source = root / "packages/demo/src/pact/demo/module.py"
    checks = root / "packages/demo/tests/test_module.py"
    units = source.with_name("units.py")
    for path, content in ((source, module), (checks, tests), (units, UNITS)):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-P", str(TOOL), str(root), "--patience", "1", *options],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={name: value for name, value in os.environ.items() if name != "FACTORY_CHANGED"},
    )
    return done.returncode, done.stdout + done.stderr


def example(name: str) -> tuple[str, str]:
    """Read one of the example modules and its tests."""
    folder = EXAMPLES / name
    module = (folder / "module.txt").read_text(encoding="utf-8")
    return module, (folder / "tests.txt").read_text(encoding="utf-8")


def rules_by_function(printed: str) -> dict[str, set[str]]:
    """List which rules each function breaks."""
    found: dict[str, set[str]] = {}
    for rule, message in re.findall(r"^\S+:\d+: ([A-Z]+) (.*)$", printed, re.MULTILINE):
        name = re.search(r"`([\w.]+)`", message)
        found.setdefault(name[1] if name else "", set()).add(rule)
    return found


def test_correct_functions_with_good_tests_pass(tmp_path: Path) -> None:
    code, printed = judge(tmp_path, *example("strong"), "--verbose")
    assert "unnoticed" not in printed
    assert (code, rules_by_function(printed)) == (0, {})


def test_tests_that_prove_little_are_found_out(tmp_path: Path) -> None:
    code, printed = judge(tmp_path, *example("weak"))
    assert code == 1
    assert rules_by_function(printed) == {
        "compared_with_itself": {"PROPERTY"},
        "only_its_type": {"PROPERTY"},
        "replaced_by_a_fake": {"PROPERTY"},
        "one_input": {"PROPERTY"},
        "only_examples": {"PROPERTY"},
        "never_tested": {"FAULTS"},
        "_helper": {"FAULTS"},
        "unseen_error": {"FAULTS"},
        "rounded_away": {"PROPERTY"},
        "special_case": {"FAULTS"},
        "factorial": {"RECUR"},
        "under_a_condition": {"PROPERTY"},
        "Outer.Inner.nested": {"PROPERTY"},
    }


def test_tests_that_check_nothing_notice_nothing(tmp_path: Path) -> None:
    module, tests = example("strong")
    idle = re.sub(r"assert (.*) ==", r"assert (\1, 0) !=", tests)
    code, printed = judge(tmp_path, module, idle)
    found = rules_by_function(printed)
    assert code == 1
    assert {"triangle", "horizon", "scaled", "Counter.count", "Stepper.advance"} <= set(found)


def test_a_module_without_tests_fails(tmp_path: Path) -> None:
    code, printed = judge(tmp_path, DOUBLE, "")
    assert (code, rules_by_function(printed)) == (1, {"double": {"FAULTS"}})


@pytest.mark.parametrize(
    ("tests", "reason"),
    [
        ("def test_a() -> None:\n    assert module.double(1) == 3\n", "before anything is broken"),
        ("def test_a() -> None:\n    __import__('os')._exit(0)\n", "ended early"),
        ("def test_a() -> None:\n    __import__('pytest').exit('done', 0)\n", "ended early"),
        ("def test_a() -> None:\n    assert False\ntest_a.__test__ = False\n", "never run"),
    ],
)
def test_tests_that_fail_stop_or_hide_are_refused(tmp_path: Path, tests: str, reason: str) -> None:
    code, printed = judge(tmp_path, DOUBLE, IMPORTS + TESTED + tests)
    assert code == 2
    assert reason in printed


CLIMB = """
def climb(n: int) -> int:
    at = 0
    while at < n:
        at += 1
    return at
"""
CLIMB_TEST = """
@given(st.integers(0, 50))
def test_climb(n: int) -> None:
    assert module.climb(n) == n
"""


def test_a_fault_that_hangs_counts_as_noticed(tmp_path: Path) -> None:
    code, printed = judge(tmp_path, CLIMB, IMPORTS + CLIMB_TEST, "--jobs", "4")
    assert (code, rules_by_function(printed)) == (0, {})


KEEPS_STATE = """
RUNNING: list[int] = []


def double(x: int) -> int:
    RUNNING.append(x)
    answer = x * 2
    RUNNING.remove(x)
    return answer
"""


def test_leftover_state_is_reported(tmp_path: Path) -> None:
    tests = f"{IMPORTS}{TESTED}    assert module.RUNNING == []\n"
    code, printed = judge(tmp_path, KEEPS_STATE, tests, "--jobs", "1")
    assert code == 1
    assert ": STATE " in printed


PROMISES = '''
class LostError(OSError):
    """The sensor is gone."""


def documented(x: int) -> int:
    """Raise both a promised error and a subclass of one.

    Raises:
        ValueError: If `x` is negative.
        OSError: If `x` is large.
    """
    if x < 0:
        raise ValueError
    if x > 10:
        raise LostError
    return x * 2


def unseen(x: int) -> int:
    """Promise an error that no test sees.

    Raises:
        KeyError: Never in these tests.
    """
    return x * 3


def silent(x: int) -> int:
    """Pass on an error without a word."""
    return x * _positive(x)


def _positive(x: int) -> int:
    if x < 0:
        raise LostError
    return x


def caught(x: int) -> int:
    """Handle an error, so that nothing comes out."""
    try:
        return silent(x)
    except OSError:
        return -1


def handed_on(call: Callable[[int], int], x: int) -> int:
    """Let through whatever a test makes up."""
    return call(x) * 2


def replaced(call: Callable[[int], int], x: int) -> int:
    """Let through an error of a kind that a test extended.

    Raises:
        OSError: If the call fails.
    """
    return call(x) * 2


@contextmanager
def doubled(x: int) -> Iterator[int]:
    """Pass back an error that was raised in the `with` block."""
    yield x * 2
'''
PROMISES_TESTS = """
import pytest


class MadeUpError(Exception):
    pass


class FakeError(OSError):
    pass


def refuse(x: int) -> int:
    raise MadeUpError


def fail(x: int) -> int:
    raise FakeError


@given(st.integers(-20, 20))
def test_all(x: int) -> None:
    assert module.unseen(x) == x + x + x
    assert module.caught(x) == (x * x if x >= 0 else -1)
    assert module.handed_on(abs, x) == abs(x) + abs(x)
    with pytest.raises(MadeUpError):
        module.handed_on(refuse, x)
    assert module.replaced(abs, x) == abs(x) + abs(x)
    with pytest.raises(OSError):
        module.replaced(fail, x)
    with module.doubled(x) as result:
        assert result == x + x
    with pytest.raises(ValueError), module.doubled(x):
        raise ValueError
    if x < 0:
        with pytest.raises(ValueError):
            module.documented(x)
        with pytest.raises(OSError):
            module.silent(x)
    elif x > 10:
        with pytest.raises(OSError):
            module.documented(x)
    else:
        assert module.documented(x) == x + x
        assert module.silent(x) == x**2
"""


def test_errors_are_compared_with_the_docstring(tmp_path: Path) -> None:
    imports = (
        "from collections.abc import Callable, Iterator\nfrom contextlib import contextmanager\n"
    )
    module = f"{imports}\n{PROMISES}"
    code, printed = judge(tmp_path, module, IMPORTS + PROMISES_TESTS)
    assert (code, rules_by_function(printed)) == (1, {"unseen": {"RAISES"}, "silent": {"RAISES"}})
    assert "promises `KeyError`" in printed
    assert "lets `LostError` out" in printed


def test_watcher_bounds_ordinary_inputs_and_preserves_finite_exhaustion(tmp_path: Path) -> None:
    class Digit(Enum):
        D0 = 0
        D1 = 1
        D2 = 2
        D3 = 3
        D4 = 4
        D5 = 5
        D6 = 6
        D7 = 7
        D8 = 8
        D9 = 9

    def open_ended(value: int) -> int:
        return value

    watcher = worker.Watcher(tmp_path, [])
    fact = worker.Fact(tests={0})
    for number in range(2_000):
        watcher.note_inputs(fact, open_ended.__code__, {"value": number})
    assert fact.all_inputs == set()
    assert not fact.exhausted
    watcher.in_property = True
    for number in range(2_000):
        watcher.note_inputs(fact, open_ended.__code__, {"value": number})
    assert len(fact.inputs) == worker.MOST_INPUTS

    def finite(first: object, second: object, third: object) -> None:
        del first, second, third

    finite_fact = worker.Fact(tests={0})
    watcher.in_property = False
    for first in Digit:
        for second in Digit:
            for third in Digit:
                given = {"first": first, "second": second, "third": third}
                watcher.note_inputs(finite_fact, finite.__code__, given)
    assert len(finite_fact.all_inputs) == 1_000
    assert finite_fact.exhausted
    watcher.note_inputs(
        finite_fact, finite.__code__, {"first": 1, "second": Digit.D0, "third": Digit.D0}
    )
    assert finite_fact.all_inputs == set()
    assert not finite_fact.exhausted


def test_no_functions_is_an_error(tmp_path: Path) -> None:
    assert judge(tmp_path, "LIMIT = 3\n", "")[0] == 2
