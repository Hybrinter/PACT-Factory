"""Good tests must pass, and tests that prove little must be found out."""

import re
import subprocess
import sys
from enum import Enum
from pathlib import Path
from unittest.mock import Mock

import pytest

import check
from codecheck import faults, strength, worker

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
    code, printed = judge(tmp_path, *example("strong"))
    assert ", 0 unnoticed, " in printed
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
KEEPS_STATE = """
RUNNING: list[int] = []


def double(x: int) -> int:
    RUNNING.append(x)
    answer = x * 2
    RUNNING.remove(x)
    return answer
"""
MANY = """
def limit(x: int) -> int:
    if x > 1000:
        return 1000 + 1 * 2 - 3
    if x < -1000:
        return -1000 - 1 * 2 + 3
    return x
"""
MANY_TEST = """
@given(st.integers(-9, 9))
def test_limit(x: int) -> None:
    assert module.limit(x) == x
"""


def test_every_missed_fault_of_a_failing_function_is_listed(tmp_path: Path) -> None:
    code, printed = judge(tmp_path, MANY, IMPORTS + MANY_TEST)
    missed = re.search(r"miss (\d+) of \d+ faults in `limit`", printed)
    assert code == 1
    assert missed
    assert len(re.findall(r"^  line \d+: ", printed, re.MULTILINE)) == int(missed[1]) > 4


def findings(printed: str) -> set[str]:
    """Take the findings out of what was printed, each with the faults listed under it."""
    return set(re.findall(r"^\S+:\d+: [A-Z]+ .*(?:\n  .*)*", printed, re.MULTILINE))


def test_all_shards_together_find_what_one_run_finds(tmp_path: Path) -> None:
    module, tests = example("weak")
    module += CLIMB + KEEPS_STATE
    tests += CLIMB_TEST + TESTED + "    assert module.RUNNING == []\n"
    whole = findings(judge(tmp_path, module, tests, "--jobs", "4")[1])
    parts = [
        judge(tmp_path, module, tests, "--jobs", "2", "--shard", f"{place}/3")
        for place in (1, 2, 3)
    ]
    found = [findings(printed) for _, printed in parts]
    assert set().union(*found) == whole
    assert any(": STATE " in finding for finding in whole)
    assert sum(map(len, found)) == len(whole)
    assert [code for code, _ in parts] == [int(bool(part)) for part in found]
    summary = r"shard ./3: (\d+) of (\d+) functions, (\d+) of (\d+) faults"
    counts = [re.findall(summary, printed)[0] for _, printed in parts]
    functions, all_functions, tried, all_faults = zip(*counts, strict=True)
    assert set(all_functions) == {str(sum(map(int, functions)))}
    assert set(all_faults) == {str(sum(map(int, tried)))}


@pytest.mark.parametrize("count", [1, 2, 4, 7])
def test_every_function_belongs_to_one_shard(count: int) -> None:
    sizes = [5, 1, 9, 2, 2, 7]
    target = faults.Target("module.py", "f", 1, 2, 0)
    fault = faults.Fault(target, faults.Kind.STUB, 0)
    plan: strength.Plan = [(target, [fault] * size) for size in sizes]
    shares = [strength.share_of(plan, place, count) for place in range(1, count + 1)]
    assert sorted(n for share in shares for n in share) == list(range(len(sizes)))
    loads = [sum(sizes[n] for n in share) for share in shares]
    assert max(loads) - min(loads) <= max(sizes)


def test_a_shard_without_functions_still_runs_the_tests(tmp_path: Path) -> None:
    empty = ("--shard", "2/2")
    code, printed = judge(tmp_path, DOUBLE, IMPORTS + TESTED, *empty)
    assert (code, findings(printed)) == (0, set())
    assert "0 of 1 functions" in printed
    wrong = "def test_a() -> None:\n    assert module.double(1) == 3\n"
    assert judge(tmp_path, DOUBLE, IMPORTS + wrong, *empty)[0] == 2


@pytest.mark.parametrize("shard", ["0/4", "5/4", "1", "1/", "a/b", "-1/4"])
def test_a_shard_that_does_not_exist_is_refused(tmp_path: Path, shard: str) -> None:
    code, printed = judge(tmp_path, DOUBLE, IMPORTS + TESTED, f"--shard={shard}")
    assert code == 2
    assert "is not K/N" in printed


def test_nothing_stays_behind_in_the_temporary_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "temporary"
    folder.mkdir()
    monkeypatch.setenv("TMPDIR", str(folder))
    writes = """
import tempfile


def test_writes(tmp_path) -> None:
    (tmp_path / "file").touch()
    tempfile.mkdtemp()
"""
    code, _ = judge(tmp_path / "root", CLIMB, IMPORTS + CLIMB_TEST + writes, "--jobs", "2")
    assert (code, list(folder.iterdir())) == (0, [])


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


def test_a_fault_that_hangs_counts_as_noticed(tmp_path: Path) -> None:
    code, printed = judge(tmp_path, CLIMB, IMPORTS + CLIMB_TEST, "--jobs", "4")
    assert (code, rules_by_function(printed)) == (0, {})
    notes = [line for line in printed.splitlines() if line.startswith(check.NOTE)]
    stuck = [line for line in notes if "hung or crashed" in line]
    assert stuck
    assert all("module.py:" in note and "`climb`" in note for note in stuck)
    assert f"{len(stuck)} replacements" in printed
    assert "strength: hang or crash" in printed
    for label in ("worker totals", "baseline max", "fault time", "mutation tests", "shard"):
        assert any(line.startswith(f"note: {label}") for line in notes)


def test_a_worker_that_starts_again_does_not_hide_how_long_the_tests_take() -> None:
    outcome = strength.Outcome()
    said = [worker.Baseline([], set(), seconds) for seconds in (9.0, 2.0)]
    job = worker.Job(Path(), [], [], [], Path(), 1.0)
    runner = strength.Runner(job, strength.SPAWN.Process(), Mock(recv=Mock(side_effect=said)))
    for _ in said:
        strength.listen(runner, outcome)
    assert outcome.seconds == 9.0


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


def test_a_free_worker_takes_the_next_fault() -> None:
    job = worker.Job(Path(), [], [], [0, 1, 2], Path(), 1.0)
    outcome = strength.Outcome(pending=[2, 1, 0])
    first, second = Mock(), Mock()
    ready = worker.Baseline([], set(), 1.0)
    first.recv.side_effect = [ready, worker.Result(0)]
    second.recv.side_effect = [ready, worker.Result(1), worker.Result(2)]
    slow = strength.Runner(job, strength.SPAWN.Process(), first)
    fast = strength.Runner(job, strength.SPAWN.Process(), second)
    for runner in (slow, fast, fast, fast, slow):
        strength.listen(runner, outcome)
    assert [message.args for message in first.send.call_args_list] == [(0,), (None,)]
    assert [message.args for message in second.send.call_args_list] == [(1,), (2,), (None,)]
    assert set(outcome.results) == {0, 1, 2}


def test_a_shard_ignores_the_other_functions_in_the_same_file() -> None:
    def another() -> None:
        pass

    code = another.__code__
    path = Path(code.co_filename)
    line = code.co_firstlineno
    targets = [
        faults.Target(path.name, "outer", line - 1, line + 2, 0),
        faults.Target(path.name, "another", line, line + 1, 1),
    ]
    assert worker.Watcher(path.parent, targets, {0}).owner(code) is None
    assert worker.Watcher(path.parent, targets, {1}).owner(code) == 1


def test_functions_without_faults_still_need_tests(tmp_path: Path) -> None:
    module = "def empty(value: int) -> tuple[()]:\n    return ()\n"
    tests = (
        IMPORTS
        + """
@given(st.integers())
def test_empty(value: int) -> None:
    assert module.empty(value) == ()
"""
    )
    code, printed = judge(tmp_path, module, tests, "--shard", "1/2")
    assert "0 of 0 faults" in printed
    assert code == 0, printed
    code, printed = judge(tmp_path, module, IMPORTS + "def test_other(): pass\n", "--shard", "1/2")
    assert code == 1
    assert "no test reaches `empty`" in printed


def test_progress_before_the_first_fault_is_bounded(capsys: pytest.CaptureFixture[str]) -> None:
    job = worker.Job(Path(), [], [], [], Path(), 1.0)
    runner = strength.Runner(job, strength.SPAWN.Process(), Mock())
    runner.phase, runner.test = "baseline", "test_slow"
    runner.since, runner.test_since = 1, 6
    assert runner.status(8) == "baseline 7.0s, current 2.0s test_slow"
    strength.show_progress([runner] * 20, strength.Outcome())
    line = capsys.readouterr().out
    assert "0 faults complete" in line
    assert line.count("test_slow") == 6


def test_replacement_time_is_included_once(capsys: pytest.CaptureFixture[str]) -> None:
    job = worker.Job(Path(), [], [], [], Path(), 1.0)
    runner = strength.Runner(job, strength.SPAWN.Process(), Mock(), since=0, replacement=True)
    outcome = strength.Outcome()
    runner.advance(outcome, "baseline", 2)
    runner.advance(outcome, "mutation", 13)
    runner.advance(outcome, "STATE", 17)
    outcome.slow["test_slow"] = 11
    outcome.report()
    report = capsys.readouterr().out
    assert "preparation 2.0s, baseline 11.0s, mutation 4.0s" in report
    assert "13.0s repeated" in report
    assert "traced test over 10s" in report
