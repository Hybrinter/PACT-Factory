"""True claims about critical code must pass; false, empty and missing ones must be found out."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

from codecheck import proof

TOOL = Path(__file__).resolve().parents[1] / "codecheck/proof.py"
MODULE = '''
"""A gimbal that may move only while tracking, and only so fast."""

import functools
from enum import Enum, auto
from pathlib import Path
from typing import NewType, Protocol

Rate = NewType("Rate", float)
LIMIT = Rate(0.5)


class Mode(Enum):
    SAFE = auto()
    IDLE = auto()
    TRACK = auto()


class Event(Enum):
    FAULT = auto()
    ARM = auto()
    START = auto()


STEPS = {(Mode.SAFE, Event.ARM): Mode.IDLE, (Mode.IDLE, Event.START): Mode.TRACK}


def step(mode: Mode, event: Event) -> Mode:
    return Mode.SAFE if event is Event.FAULT else STEPS.get((mode, event), mode)


def limited(rate: Rate) -> Rate:
    if rate != rate:
        return Rate(0.0)
    return max(Rate(-LIMIT), min(LIMIT, rate))


def clipped(count: int) -> int:
    return 900 if count == 123457 else max(-500, min(500, count))


@functools.cache
def halved(count: int) -> int:
    return count // 2


class Gimbal(Protocol):
    def move(self, rate: Rate) -> None: ...


class Pointing:
    def __init__(self, gimbal: Gimbal) -> None:
        self.gimbal = gimbal

    def send(self, mode: Mode, rate: Rate) -> bool:
        if mode is not Mode.TRACK or not -LIMIT <= rate <= LIMIT:
            return False
        self.gimbal.move(rate)
        return True


def forget(name: str) -> None:
    Path(name).unlink()


def total(counts: list[int]) -> int:
    return sum(max(0, count) for count in counts)
'''
PROOFS = """
import sys

from pact.demo import module
from pact.demo.module import LIMIT, Event, Mode, Pointing, Rate, limited


class Recorder:
    def __init__(self) -> None:
        self.moves: list[Rate] = []

    def move(self, rate: Rate) -> None:
        self.moves.append(rate)

"""
TRUE = """
def prove_a_fault_always_leads_to_safe(mode: Mode, event: Event) -> None:
    after = module.step(mode, event)
    assert after is Mode.SAFE or event is not Event.FAULT
    assert after is not Mode.TRACK or mode is not Mode.SAFE
    assert module.step(Mode.IDLE, Event.START) is Mode.TRACK


def prove_the_rate_stays_in_range(rate: Rate) -> None:
    result = limited(rate)
    assert -LIMIT <= result <= LIMIT
    assert result == rate or not -LIMIT <= rate <= LIMIT


def prove_the_gimbal_moves_only_when_allowed(mode: Mode, rate: Rate) -> None:
    gimbal = Recorder()
    sent = Pointing(gimbal).send(mode, rate)
    allowed = mode is Mode.TRACK and -LIMIT <= rate <= LIMIT
    assert sent == allowed
    assert gimbal.moves == ([rate] if allowed else [])


def prove_a_half_is_exact(count: int) -> None:
    assert 0 <= count - 2 * module.halved(count) <= 1
"""


def write(root: Path, proofs: str, module: str = MODULE, powerful: str = "") -> None:
    """Write a small repository with a module and some proofs about it."""
    files = {
        "packages/demo/src/pact/demo/module.py": module,
        "tests/acceptance/proofs/demo.py": PROOFS + proofs if proofs else "",
        "pyproject.toml": f"[tool.codecheck]\npowerful = [{powerful}]\n",
    }
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if content:
            path.write_text(content, encoding="utf-8")


def judge(root: Path, proofs: str, *options: str, powerful: str = "") -> tuple[int, str]:
    """Judge the module by some proofs; return the exit code and what was printed."""
    write(root, proofs, powerful=powerful)
    done = subprocess.run(
        [sys.executable, "-P", str(TOOL), str(root), "--patience", "30", *options],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return done.returncode, done.stdout + done.stderr


def found(printed: str) -> dict[str, str]:
    """List which rule each claim or function breaks."""
    pairs = re.findall(r"^\S+:\d+: ([A-Z]+) .*?`([\w.]+)`", printed, re.MULTILINE)
    return {name: rule for rule, name in pairs}


def test_true_claims_are_proven(tmp_path: Path) -> None:
    code, printed = judge(tmp_path, TRUE, "--jobs", "4")
    assert (code, found(printed)) == (0, {}), printed
    assert "4 of 4 claims proven" in printed


FALSE = """
def prove_one_wrong_input_among_all_is_found(count: int) -> None:
    assert module.clipped(count) <= 500


def prove_every_pair_is_tried(mode: Mode, event: Event) -> None:
    assert module.step(mode, event) is not Mode.TRACK or mode is Mode.TRACK


def prove_two_first_claims_are_no_assumptions(count: int) -> None:
    assert module.clipped(count) == 1
    assert module.clipped(count) == 2


def prove_an_error_breaks_a_claim(count: int) -> None:
    assert 10 // (module.clipped(count) - 7) < 11


def prove_nothing_is_deleted(name: str) -> None:
    module.forget(name)


def prove_leaving_early_is_noticed(count: int) -> None:
    module.clipped(count)
    sys.exit(0)


def prove_inputs_have_types(count) -> None:
    assert module.clipped(count) <= 900


def prove_a_missing_function_fails(count: int) -> None:
    assert module.removed(count) == count
"""


def test_claims_that_do_not_hold_are_found_out(tmp_path: Path) -> None:
    code, printed = judge(tmp_path, FALSE, "--jobs", "4")
    names = re.findall(r"^def (prove_\w+)", FALSE, re.MULTILINE)
    assert code == 1
    assert found(printed) == dict.fromkeys(names, "PROOF"), printed
    assert "prove_one_wrong_input_among_all_is_found(123457)" in printed
    assert "prove_every_pair_is_tried(Mode.IDLE, Event.START)" in printed
    assert "hand it a stand-in" in printed


OPEN = """
def prove_a_loop_without_a_limit(counts: list[int]) -> None:
    assert module.total(counts) >= 0
"""


def test_a_claim_that_cannot_be_finished_fails(tmp_path: Path) -> None:
    code, printed = judge(tmp_path, OPEN, "--patience", "2")
    assert (code, found(printed)) == (1, {"prove_a_loop_without_a_limit": "PROOF"}), printed
    assert "was not proven within 2 s" in printed


EMPTY = """
def prove_only_what_must_not_happen(rate: Rate) -> None:
    gimbal = Recorder()
    Pointing(gimbal).send(Mode.SAFE, rate)
    assert gimbal.moves == []


def prove_an_impossible_case(count: int) -> None:
    if count > 5 and count < 3:
        assert module.halved(count) == 99


def prove_nothing_of_ours(count: int) -> None:
    assert count + 1 > count
"""


def test_claims_that_say_too_little_are_found_out(tmp_path: Path) -> None:
    code, printed = judge(tmp_path, EMPTY, "--jobs", "4")
    assert code == 1
    assert found(printed) == {
        "Pointing.send": "IDLE",
        "halved": "IDLE",
        "prove_nothing_of_ours": "IDLE",
    }, printed


def test_a_file_without_claims_fails(tmp_path: Path) -> None:
    code, printed = judge(tmp_path, "x = 1\n")
    assert (code, found(printed)) == (1, {"prove_": "PROOF"})


@pytest.mark.parametrize(
    ("powerful", "guilty"),
    [
        ("", {}),
        ('"pact.demo.module.Gimbal.move"', {"Pointing.send": "POWER"}),
        ('"pact.demo.module.halved"', {}),
        ('"pact.demo.module.gone"', {"pact.demo.module.gone": "POWER"}),
    ],
)
def test_powerful_calls_need_a_proof(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], powerful: str, guilty: dict[str, str]
) -> None:
    write(tmp_path, "", powerful=powerful)
    code, printed = proof.main([str(tmp_path)]), capsys.readouterr().out
    assert (code, found(printed)) == (int(bool(guilty)), guilty), printed


def test_a_proof_allows_a_powerful_call(tmp_path: Path) -> None:
    start = TRUE.index("def prove_the_gimbal")
    claim = TRUE[start : TRUE.index("def prove_a_half")]
    code, printed = judge(tmp_path, claim, powerful='"pact.demo.module.Gimbal.move"')
    assert (code, found(printed)) == (0, {}), printed


@pytest.mark.parametrize(
    "line",
    [
        "def swing(rate: Rate) -> None:\n    m.turn(rate)",
        "def swing(rate: Rate) -> None:\n    quick(rate)",
        "def swing(rate: Rate) -> None:\n    later = quick\n    later(rate)",
        "MOVES = {'fast': quick}",
    ],
)
def test_other_names_for_a_powerful_call_are_seen(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], line: str
) -> None:
    motor = tmp_path / "packages/demo/src/pact/demo/motor.py"
    motor.parent.mkdir(parents=True)
    motor.write_text("def turn(rate: float) -> None:\n    print(rate)\n", encoding="utf-8")
    module = (
        f"from pact.demo import motor as m\nfrom pact.demo.motor import turn as quick\n{line}\n"
    )
    write(tmp_path, "", module, '"pact.demo.motor.turn"')
    code, printed = proof.main([str(tmp_path)]), capsys.readouterr().out
    assert code == 1
    assert "module.py" in printed
    assert " POWER " in printed


def test_a_claim_that_hangs_fails(tmp_path: Path) -> None:
    claim = "def prove_forever() -> None:\n    while module.clipped(1):\n        pass\n"
    code, printed = judge(tmp_path, claim, "--patience", "1")
    assert code == 1
    assert "one of them hangs" in printed


def test_a_repository_that_needs_no_proof_passes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write(tmp_path, "")
    assert proof.main([str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "0 problems"


def test_idle_short_circuits_once_one_proof_catches_a_stub(tmp_path: Path) -> None:
    claims = """
def prove_a_first_check(mode: Mode, event: Event) -> None:
    assert module.step(mode, event) is Mode.SAFE or event is not Event.FAULT
    assert module.step(Mode.IDLE, Event.START) is Mode.TRACK


def prove_b_second_check(mode: Mode, event: Event) -> None:
    assert module.step(mode, event) in set(Mode)
    assert module.step(Mode.SAFE, Event.ARM) is Mode.IDLE
"""
    code, printed = judge(tmp_path, claims, "--jobs", "2")
    assert (code, found(printed)) == (0, {}), printed
    assert "2 of 2 claims proven; 1 tried on broken code" in printed


def test_idle_tries_later_proofs_when_the_first_does_not_catch_the_stub(tmp_path: Path) -> None:
    claims = """
def prove_a_passive_check() -> None:
    assert (module.halved(0), 1)[1] == 1


def prove_b_active_check(count: int) -> None:
    assert 0 <= count - 2 * module.halved(count) <= 1


def prove_c_extra_check(count: int) -> None:
    assert module.halved(count) == count // 2
"""
    code, printed = judge(tmp_path, claims, "--jobs", "2")
    assert (code, found(printed)) == (0, {}), printed
    assert "3 of 3 claims proven; 4 tried on broken code" in printed


def test_nothing_to_check_is_not_a_pass(tmp_path: Path) -> None:
    assert proof.main([str(tmp_path)]) == 2
