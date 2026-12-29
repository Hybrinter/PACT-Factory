"""Tests of the time limits and of when a task is done. All limits of the gimbal are invented."""

import math
from dataclasses import replace

from hypothesis import given
from hypothesis import strategies as st

from pact.common.contracts.commands import DiagnosisStep, FindReference, SlowMove, TakeRawImages
from pact.common.contracts.health import FaultKind, GimbalFault, Mode, OtherFault, Process
from pact.common.contracts.units import Radians, Seconds
from pact.flight.motion.limits import Limits
from pact.flight.motion.mode_state import ModeState, first_state, note_fault
from pact.flight.motion.task import (
    Task,
    is_over,
    may_search,
    new_task,
    note_angles,
    overdue,
    target_of,
    which_search,
)
from pact.flight.motion.watch import Order

LIMITS = Limits(
    lowest=Radians(math.radians(2)),
    highest=Radians(math.radians(90)),
    tolerance=Radians(0.005),
    braking_time=Seconds(0.25),
    longest_search=Seconds(100.0),
)
MOVE = SlowMove(off_nadir_angle=Radians(1.0))
STEPS: tuple[DiagnosisStep, ...] = (MOVE, FindReference(), TakeRawImages(count=2))
CASES: tuple[tuple[Mode, DiagnosisStep | None], ...] = (
    *((mode, None) for mode in Mode if mode is not Mode.DIAGNOSIS),
    *((Mode.DIAGNOSIS, step) for step in STEPS),
)
SEARCHES = ((Mode.STOW, None), (Mode.INITIALIZATION, None), (Mode.DIAGNOSIS, STEPS[1]))
OTHERS = frozenset({Process.OBSERVER, Process.COURIER})
KNOWN = Radians(0.5)
FRESH = new_task(must_clear=False, settings_digest=None)
DONE = replace(FRESH, has_arrived=True, finished=OTHERS)

cases = st.sampled_from(CASES)
times = st.floats(0, 400).map(Seconds)


def state_in(mode: Mode, step: DiagnosisStep | None) -> ModeState:
    return replace(first_state("start", Seconds(0.0)), mode=mode, step=step)


def broken(state: ModeState) -> ModeState:
    noted = note_fault(state, GimbalFault.MOTOR_OFF, "overload", Seconds(0.0))
    return replace(noted, mode=state.mode, step=state.step)


def kinds(state: ModeState, task: Task, angle: Radians | None, uptime: Seconds) -> set[FaultKind]:
    found = list(overdue(state, task, angle, uptime, LIMITS))
    assert all(text for _, text in found)
    return {kind for kind, _ in found}


@given(cases, st.floats(0.1, 1.5))
def test_only_a_stow_and_a_slow_movement_have_a_target(
    case: tuple[Mode, DiagnosisStep | None], angle: float
) -> None:
    mode, step = case
    if isinstance(step, SlowMove):
        step = SlowMove(off_nadir_angle=Radians(angle))
    wanted = {Mode.STOW: LIMITS.highest}.get(mode)
    if isinstance(step, SlowMove):
        wanted = Radians(angle)
    assert target_of(state_in(mode, step), LIMITS) == wanted


@given(cases, times, st.none() | times)
def test_a_search_needs_a_purpose_time_and_a_working_gimbal(
    case: tuple[Mode, DiagnosisStep | None], uptime: Seconds, since: Seconds | None
) -> None:
    state, task = state_in(*case), replace(FRESH, search_since=since)
    has_time = since is None or uptime - since < Seconds(100.0)
    assert may_search(state, task, uptime, LIMITS) == (case in SEARCHES and has_time)
    assert not may_search(broken(state), task, uptime, LIMITS)


@given(st.floats(-0.02, 0.02), st.floats(-0.02, 0.02))
def test_a_movement_has_arrived_after_two_angles_at_the_target(one: float, other: float) -> None:
    target = Radians(1.0)
    before, angle = target + Radians(one), target + Radians(other)
    is_there = max(abs(before - target), abs(angle - target)) <= Radians(0.005)
    arrived = note_angles(FRESH, target, before, angle, LIMITS)
    assert arrived == replace(FRESH, has_arrived=is_there)
    assert note_angles(FRESH, target, None, target, LIMITS) == FRESH
    assert note_angles(FRESH, target, target, None, LIMITS) == FRESH
    assert note_angles(FRESH, None, target, target, LIMITS) == FRESH
    searching = replace(FRESH, search_since=Seconds(1.0))
    assert note_angles(searching, None, None, angle, LIMITS) == FRESH
    assert note_angles(searching, None, angle, None, LIMITS) == searching
    kept = note_angles(replace(FRESH, has_arrived=True), target, Radians(0.0), angle, LIMITS)
    assert kept.has_arrived


@given(times)
def test_a_search_that_takes_too_long_is_a_fault_once(uptime: Seconds) -> None:
    for case in SEARCHES:
        state, task = state_in(*case), replace(FRESH, search_since=Seconds(0.0), finished=OTHERS)
        found = kinds(state, task, None, min(uptime, Seconds(119.0)))
        assert found == ({GimbalFault.REFERENCE_NOT_FOUND} if uptime >= Seconds(100.0) else set())
        early = min(uptime, Seconds(119.0))
        assert kinds(broken(state), task, None, early) == set()
        assert kinds(state, task, KNOWN, early) == set()
        assert kinds(state, replace(task, search_since=None), None, early) == set()
        late = replace(task, search_since=Seconds(250.0), has_arrived=True)
        assert kinds(state, late, None, Seconds(300.0)) == {GimbalFault.REFERENCE_NOT_FOUND}
        assert kinds(broken(state), late, None, Seconds(300.0)) == set()


@given(cases, times)
def test_every_mode_that_ends_has_a_time_limit(
    case: tuple[Mode, DiagnosisStep | None], uptime: Seconds
) -> None:
    mode, step = case
    limits = {Mode.INITIALIZATION: 120.0, Mode.DIAGNOSIS: 300.0, Mode.STOW: 300.0}
    is_late = uptime >= Seconds(limits.get(mode, math.inf))
    missing: set[FaultKind] = set()
    if mode is Mode.INITIALIZATION:
        missing = {OtherFault.OBSERVER_SILENT, OtherFault.COURIER_SILENT}
    elif isinstance(step, TakeRawImages):
        missing = {OtherFault.OBSERVER_SILENT}
    elif mode is Mode.STOW or isinstance(step, SlowMove):
        missing = {GimbalFault.NOT_ARRIVED}
    state = state_in(mode, step)
    assert kinds(state, FRESH, KNOWN, uptime) == (missing if is_late else set())
    done = DONE
    assert kinds(state, done, KNOWN, uptime) == set()
    ends = mode in {Mode.INITIALIZATION, Mode.DIAGNOSIS}
    assert is_over(state, done, KNOWN, uptime, LIMITS) == ends
    is_done_already = isinstance(step, FindReference)
    assert is_over(state, FRESH, KNOWN, uptime, LIMITS) == (ends and (is_late or is_done_already))


def test_a_task_waits_for_a_search_that_can_still_succeed() -> None:
    for case in SEARCHES[1:]:
        state, task = state_in(*case), replace(FRESH, finished=OTHERS)
        early = Seconds(5.0)
        assert not is_over(state, task, None, early, LIMITS)
        assert is_over(broken(state), task, None, early, LIMITS)
        assert is_over(state, task, KNOWN, early, LIMITS)
    waiting = state_in(Mode.INITIALIZATION, None)
    one_part = replace(FRESH, finished=frozenset({Process.OBSERVER}))
    assert not is_over(waiting, one_part, KNOWN, Seconds(5.0), LIMITS)


@given(must_clear=st.booleans(), digest=st.none() | st.text())
def test_a_new_task_has_done_nothing(*, must_clear: bool, digest: str | None) -> None:
    task = new_task(must_clear=must_clear, settings_digest=digest)
    assert (task.search_since, task.has_arrived, task.finished) == (None, False, frozenset())
    assert (task.must_clear, task.settings_digest) == (must_clear, digest)


@given(st.floats(0, 100), st.floats(0, 100))
def test_a_search_looks_back_for_5_seconds_unless_the_mark_lies_ahead(
    degrees: float, passed: float
) -> None:
    angle, now = Radians(math.radians(degrees)), Seconds(7.0)
    began = replace(FRESH, search_since=now)
    first = Order.FIND_REFERENCE if degrees < 85.99 else Order.LOOK_BACK
    if not 85.99 <= degrees <= 86.01:
        assert which_search(FRESH, angle, now) is first
        later = which_search(began, angle, now + Seconds(passed))
        if not 4.99 <= passed <= 5.01:
            assert later is (first if passed < 5 else Order.FIND_REFERENCE)
    assert which_search(FRESH, None, now) is Order.LOOK_BACK
