"""Tests of the list of faults and of the orders for a mode. All times and limits are invented."""

import math
from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.common.contracts.commands import (
    Diagnose,
    DiagnosisStep,
    EnterSafeMode,
    EnterStandby,
    FindReference,
    Initialize,
    Knowledge,
    ModeCommand,
    Observe,
    Outcome,
    SlowMove,
    Stow,
    TakeRawImages,
)
from pact.common.contracts.health import Danger, FaultKind, GimbalFault, Mode, OtherFault
from pact.common.contracts.messages import FaultNotice, ModeRequest
from pact.common.contracts.units import Radians, Seconds
from pact.flight.motion.limits import Limits
from pact.flight.motion.mode_state import (
    ModeState,
    Readiness,
    end_task,
    first_state,
    handle_order,
    handle_orders,
    hear_notice,
    note_fault,
)

START = "this start"
DIGEST = "a digest"
READY = Readiness(
    knows_position=True,
    settings_digest=DIGEST,
    limits=Limits(
        lowest=Radians(math.radians(2)),
        highest=Radians(math.radians(90)),
        tolerance=Radians(math.radians(0.1)),
        braking_time=Seconds(0.25),
        longest_search=Seconds(100.0),
    ),
)
NOW = Seconds(50.0)
KINDS: tuple[FaultKind, ...] = (*Danger, *GimbalFault, *OtherFault)
STEPS: tuple[DiagnosisStep, ...] = (
    SlowMove(off_nadir_angle=Radians(1.0)),
    FindReference(),
    TakeRawImages(count=2),
)

kinds = st.sampled_from(KINDS)
times = st.floats(0, 1e7).map(Seconds)
numbers = st.integers(1, 1000)


def commands(known: Knowledge) -> tuple[ModeCommand, ...]:
    return (
        EnterSafeMode(),
        Initialize(known=known),
        EnterStandby(known=known),
        Stow(known=known),
        Observe(known=known, settings_digest=DIGEST),
        *(Diagnose(known=known, step=step) for step in STEPS),
    )


def knowing(state: ModeState) -> Knowledge:
    return Knowledge(start=state.start, fault_number=state.last_fault)


def answered(
    state: ModeState, command: ModeCommand, number: int, readiness: Readiness = READY
) -> tuple[ModeState, str]:
    request = ModeRequest(number=number, command=command)
    after, reply = handle_order(state, request, readiness, NOW)
    assert reply.number == number
    assert (reply.outcome is Outcome.REFUSED) == bool(reply.reason)
    return after, reply.reason


def order(state: ModeState, command: ModeCommand, number: int) -> ModeState:
    after, reason = answered(state, command, number)
    assert reason == ""
    return after


def initialized() -> ModeState:
    fresh = first_state(START, Seconds(0.0))
    begun = order(fresh, Initialize(known=knowing(fresh)), 1)
    return end_task(begun, NOW)


@given(st.text(), times)
def test_every_start_waits_in_safe_mode(start: str, uptime: Seconds) -> None:
    state = first_state(start, uptime)
    assert (state.start, state.mode, state.mode_since) == (start, Mode.SAFE, uptime)
    assert (state.mode_order, state.step, state.last_order) == (None, None, None)
    assert (state.cleared_at, state.faults) == (uptime, ())
    assert (state.last_fault, state.last_serious_fault, state.is_initialized) == (0, 0, False)


@given(kinds, times, times, st.text(), st.text())
def test_a_repeated_fault_is_counted(
    kind: FaultKind, first: Seconds, then: Seconds, one: str, other: str
) -> None:
    listed = note_fault(first_state(START, Seconds(0.0)), kind, one, first)
    (entry,) = listed.faults
    assert (entry.number, entry.kind, entry.count, entry.text) == (1, kind, 1, one)
    assert (entry.first_noticed, entry.last_noticed) == (first, first)
    (entry,) = note_fault(listed, kind, other, then).faults
    assert (entry.count, entry.text) == (2, other)
    assert (entry.first_noticed, entry.last_noticed) == (first, then)
    assert entry.number == (2 if isinstance(kind, Danger) else 1)


@given(kinds, times)
def test_a_fault_ends_observing_and_says_when(kind: FaultKind, uptime: Seconds) -> None:
    observing = order(
        initialized(), Observe(known=knowing(initialized()), settings_digest=DIGEST), 2
    )
    assert (observing.mode, observing.mode_order) == (Mode.OBSERVING, 2)
    after = note_fault(observing, kind, "it failed", uptime)
    assert (after.mode, after.mode_since, after.mode_order) == (Mode.SAFE, uptime, None)
    assert after.last_order == 2


@given(st.lists(st.tuples(kinds, st.integers(0, 7), st.booleans()), max_size=30))
def test_nothing_but_an_order_leaves_safe_mode(events: list[tuple[FaultKind, int, bool]]) -> None:
    state = initialized()
    for number, (kind, choice, is_order) in enumerate(events, start=2):
        before = state
        if is_order:
            state, _ = answered(state, commands(knowing(state))[choice], number)
            assert state.last_order == number
        else:
            state = end_task(note_fault(state, kind, "it failed", NOW), NOW)
            assert state.mode in {before.mode, Mode.SAFE}
        listed = [fault.number for fault in state.faults]
        assert listed == sorted(set(listed))
        assert max(listed, default=0) <= state.last_fault
        assert state.last_serious_fault <= state.last_fault
        assert before.last_fault <= state.last_fault
        assert (state.step is None) == (state.mode is not Mode.DIAGNOSIS)
        assert state.mode is not Mode.OBSERVING or state.faults == ()


@given(st.floats(0, 100), st.floats(0, 100))
def test_a_notice_from_before_the_order_to_observe_is_ignored(
    noticed_at: float, cleared_at: float
) -> None:
    notice = FaultNotice(kind=OtherFault.CAMERA, text="no image", noticed_at=Seconds(noticed_at))
    state = replace(initialized(), cleared_at=Seconds(cleared_at))
    after = hear_notice(state, notice, Seconds(200.0))
    assert (after == state) == (noticed_at < cleared_at)
    if noticed_at >= cleared_at:
        (entry,) = after.faults
        assert (entry.kind, entry.text, entry.count) == (OtherFault.CAMERA, "no image", 1)
        assert entry.last_noticed == Seconds(200.0)
        assert hear_notice(after, notice, Seconds(201.0)) == after
        later = replace(notice, noticed_at=Seconds(202.0))
        assert hear_notice(after, later, Seconds(203.0)).faults[0].count == 2


def test_a_fault_just_after_the_order_to_observe_is_not_lost() -> None:
    observe = Observe(known=knowing(initialized()), settings_digest=DIGEST)
    observing = order(initialized(), observe, 2)
    notice = FaultNotice(kind=OtherFault.CAMERA, text="no image", noticed_at=NOW + Seconds(0.01))
    assert hear_notice(observing, notice, NOW + Seconds(0.05)).mode is Mode.SAFE


@given(times)
def test_an_initialization_ended_by_a_danger_does_not_count(uptime: Seconds) -> None:
    fresh = first_state(START, Seconds(0.0))
    begun = order(fresh, Initialize(known=knowing(fresh)), 1)
    assert begun.mode is Mode.INITIALIZATION
    after = end_task(note_fault(begun, Danger.NO_CONTACT, "three weeks", uptime), uptime)
    assert (after.mode, after.is_initialized) == (Mode.SAFE, False)
    broken = end_task(note_fault(begun, GimbalFault.MOTOR_OFF, "too hot", uptime), uptime)
    assert (broken.mode, broken.is_initialized) == (Mode.SAFE, True)
    assert broken.mode_since == uptime


def test_damaged_settings_can_be_replaced_in_one_contact() -> None:
    before = replace(initialized(), mode=Mode.OBSERVING)
    damaged = note_fault(before, OtherFault.SETTINGS, "the card cannot be read", NOW)
    assert damaged.mode is Mode.SAFE
    known = Knowledge(start=START, fault_number=1)
    standby = order(damaged, EnterStandby(known=known), 10)
    assert (standby.mode, len(standby.faults)) == (Mode.STANDBY, 1)
    repeated = note_fault(standby, OtherFault.SETTINGS, "the card cannot be read", NOW)
    assert repeated.mode is Mode.STANDBY
    observing = order(repeated, Observe(known=known, settings_digest=DIGEST), 12)
    assert (observing.mode, observing.faults) == (Mode.OBSERVING, ())
    interrupted = note_fault(standby, OtherFault.CAMERA, "no image", NOW)
    observe = Observe(known=known, settings_digest=DIGEST)
    refused, reason = answered(interrupted, observe, 12)
    assert refused.mode is Mode.SAFE
    assert reason == "there is a newer fault than the order names"


def test_a_stow_ignores_newer_faults_that_do_not_matter_to_it() -> None:
    known = Knowledge(start=START, fault_number=0)
    camera = note_fault(initialized(), OtherFault.CAMERA, "no image", NOW)
    stowing = order(camera, Stow(known=known), 5)
    assert (stowing.mode, len(stowing.faults)) == (Mode.STOW, 1)
    motor = note_fault(camera, GimbalFault.MOTOR_OFF, "too hot", NOW)
    assert "newer fault" in answered(motor, Stow(known=known), 5)[1]


def test_a_stow_ordered_again_begins_anew() -> None:
    state = order(initialized(), Stow(known=knowing(initialized())), 5)
    request = ModeRequest(number=6, command=Stow(known=knowing(state)))
    again, _ = handle_order(state, request, READY, Seconds(99.0))
    assert (again.mode_order, again.mode_since) == (6, Seconds(99.0))
    standby = order(initialized(), EnterStandby(known=knowing(initialized())), 5)
    still = order(standby, EnterStandby(known=knowing(standby)), 6)
    assert (still.mode_order, still.last_order) == (5, 6)


@pytest.mark.parametrize(
    ("command", "readiness", "why"),
    [
        (
            Stow(known=Knowledge(start="older", fault_number=0)),
            READY,
            "the order is meant for another start of the payload",
        ),
        (
            Stow(known=Knowledge(start=START, fault_number=1)),
            READY,
            "the order names a fault that has not happened",
        ),
        (
            Observe(known=Knowledge(start=START, fault_number=0), settings_digest="other"),
            READY,
            "the observer is silent or uses other settings",
        ),
        (
            Observe(known=Knowledge(start=START, fault_number=0), settings_digest=DIGEST),
            replace(READY, knows_position=False),
            "the position of the gimbal is not known",
        ),
        (
            Diagnose(known=Knowledge(start=START, fault_number=0), step=STEPS[0]),
            replace(READY, knows_position=False),
            "the position of the gimbal is not known",
        ),
        (
            Diagnose(known=Knowledge(start=START, fault_number=0), step=FindReference()),
            READY,
            "the position of the gimbal is known already",
        ),
        (
            Diagnose(known=Knowledge(start=START, fault_number=0), step=TakeRawImages(count=0)),
            READY,
            "there is no image to take",
        ),
    ],
)
def test_a_refusal_says_what_is_missing(
    command: ModeCommand, readiness: Readiness, why: str
) -> None:
    after, reason = answered(initialized(), command, 5, readiness)
    assert after == replace(initialized(), last_order=5)
    assert reason == why


def test_one_raw_image_is_enough_for_a_diagnosis() -> None:
    step = TakeRawImages(count=1)
    after = order(initialized(), Diagnose(known=knowing(initialized()), step=step), 2)
    assert (after.mode, after.step) == (Mode.DIAGNOSIS, step)


def test_other_refusals_say_why_too() -> None:
    fresh = first_state(START, Seconds(0.0))
    first = Diagnose(known=knowing(fresh), step=TakeRawImages(count=1))
    assert "no initialization" in answered(fresh, first, 1)[1]
    _, late = answered(initialized(), Stow(known=knowing(initialized())), 1)
    assert late == "this order or a later one has come before"
    observing = order(
        initialized(), Observe(known=knowing(initialized()), settings_digest=DIGEST), 2
    )
    wrong, reason = answered(observing, EnterStandby(known=knowing(observing)), 3)
    assert "not possible in this mode: observing" in reason
    assert wrong.mode is Mode.OBSERVING


@given(st.floats(-1, 3))
def test_a_slow_movement_has_to_end_within_the_range(angle: float) -> None:
    step = SlowMove(off_nadir_angle=Radians(angle))
    after, reason = answered(initialized(), Diagnose(known=knowing(initialized()), step=step), 2)
    if math.radians(2) <= angle <= math.radians(90):
        assert (after.mode, after.step) == (Mode.DIAGNOSIS, step)
    else:
        assert reason == "the angle is outside the range of the gimbal"


@given(number=numbers, stop_number=numbers, choice=st.integers(1, 7), comes_first=st.booleans())
def test_the_order_for_safe_mode_wins_its_step(
    number: int, stop_number: int, choice: int, *, comes_first: bool
) -> None:
    state = note_fault(initialized(), GimbalFault.MOTOR_OFF, "too hot", NOW)
    other = ModeRequest(number=number + 1, command=commands(knowing(state))[choice])
    stop = ModeRequest(number=stop_number + 1, command=EnterSafeMode())
    requests = (stop, other) if comes_first else (other, stop)
    after, replies = handle_orders(state, requests, READY, NOW)
    assert after.mode is Mode.SAFE
    assert after.last_order == max(number, stop_number) + 1
    assert after.faults == state.faults
    reasons = ["", "an order for safe mode came at the same time"]
    assert [reply.reason for reply in replies] == (reasons if comes_first else reasons[::-1])
    assert [reply.number for reply in replies] == [request.number for request in requests]


@given(numbers)
def test_orders_without_one_for_safe_mode_are_handled_in_turn(number: int) -> None:
    state = initialized()
    requests = (
        ModeRequest(number=number + 1, command=EnterStandby(known=knowing(state))),
        ModeRequest(number=number + 2, command=Stow(known=knowing(state))),
    )
    after, replies = handle_orders(state, requests, READY, NOW)
    assert [(reply.number, reply.reason) for reply in replies] == [
        (number + 1, ""),
        (number + 2, ""),
    ]
    assert (after.mode, after.mode_order, after.last_order) == (Mode.STOW, number + 2, number + 2)
    assert handle_orders(state, (), READY, NOW) == (state, ())
