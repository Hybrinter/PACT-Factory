"""The code follows the owner's table of modes, `modes.toml`, in every cell (SAF-020).

The other claims are about the list of faults and about which orders count (SAF-010, 013, 016).
"""

import math
import tomllib
from collections import Counter
from dataclasses import replace
from enum import Enum
from itertools import product
from pathlib import Path

from pact.common.contracts.commands import (
    CommandReply,
    Diagnose,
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
from pact.flight.motion.modes import FIRST_MODE, Event, next_mode

TABLE = tomllib.loads(Path(__file__).with_name("modes.toml").read_text(encoding="utf-8"))
TEXTS = {"means", "why"}
START, OTHER_START, DIGEST = "this start", "another start", "a digest"
BEGAN, NOW = Seconds(100.0), Seconds(200.0)
LAST_ORDER, NEXT_ORDER = 7, 8
BOTH = (False, True)
KINDS: tuple[FaultKind, ...] = (*Danger, *GimbalFault, *OtherFault)
STOP = EnterSafeMode()
LIMITS = Limits(
    lowest=Radians(math.radians(2)),
    highest=Radians(math.radians(90)),
    tolerance=Radians(0.001),
    braking_time=Seconds(0.25),
    longest_search=Seconds(100.0),
)


class Order(Enum):
    """Every order that needs a proof of what its sender knew."""

    INITIALIZE = "initialize"
    STANDBY = "standby"
    STOW = "stow"
    OBSERVE = "observe"
    MOVE = "move"
    SEARCH = "search"
    IMAGES = "images"


GOALS = {
    Order.INITIALIZE: Mode.INITIALIZATION,
    Order.STANDBY: Mode.STANDBY,
    Order.STOW: Mode.STOW,
    Order.OBSERVE: Mode.OBSERVING,
}
HARMLESS = {GimbalFault.MOTOR_OFF, *OtherFault}
CLEARS_THE_GIMBAL = {Order.INITIALIZE, Order.STOW, Order.MOVE, Order.SEARCH}


def command_for(order: Order, known: Knowledge) -> ModeCommand:
    angle = Radians(1.0)
    commands: dict[Order, ModeCommand] = {
        Order.INITIALIZE: Initialize(known=known),
        Order.STANDBY: EnterStandby(known=known),
        Order.STOW: Stow(known=known),
        Order.OBSERVE: Observe(known=known, settings_digest=DIGEST),
        Order.MOVE: Diagnose(known=known, step=SlowMove(off_nadir_angle=angle)),
        Order.SEARCH: Diagnose(known=known, step=FindReference()),
        Order.IMAGES: Diagnose(known=known, step=TakeRawImages(count=3)),
    }
    return commands[order]


def request_for(
    order: Order,
    state: ModeState,
    *,
    start: str = START,
    number: int = NEXT_ORDER,
    seen: int | None = None,
) -> ModeRequest:
    fault_number = state.last_fault if seen is None else seen
    known = Knowledge(start=start, fault_number=fault_number)
    return ModeRequest(number=number, command=command_for(order, known))


def ready_for(order: Order) -> Readiness:
    knows_position = order is not Order.SEARCH
    return Readiness(knows_position=knows_position, settings_digest=DIGEST, limits=LIMITS)


def state_in(mode: Mode) -> ModeState:
    fresh = first_state(START, BEGAN)
    return replace(fresh, mode=mode, is_initialized=True, last_order=LAST_ORDER, mode_order=1)


def with_faults(state: ModeState, *kinds: FaultKind) -> ModeState:
    mode = state.mode
    for kind in kinds:
        state = note_fault(state, kind, "it failed", BEGAN)
    return replace(state, mode=mode)


def notice_of(kind: OtherFault, noticed_at: Seconds) -> FaultNotice:
    return FaultNotice(kind=kind, text="it failed", noticed_at=noticed_at)


def is_refused(reply: CommandReply) -> bool:
    assert (reply.outcome is Outcome.REFUSED) == (reply.reason != "")
    return reply.outcome is Outcome.REFUSED


def is_unchanged(before: ModeState, after: ModeState) -> bool:
    return replace(after, last_order=before.last_order) == before


def prove_the_code_follows_every_cell_of_the_table(mode: Mode, event: Event) -> None:
    assert set(TABLE) == {str(row) for row in Event}
    assert set(TABLE[event]) == {str(column) for column in Mode} | TEXTS
    cell = TABLE[event][mode]
    wanted = {"stays": mode, "refused": None}
    assert next_mode(mode, event) is (wanted[cell] if cell in wanted else Mode(cell))


def prove_every_start_leads_to_safe_mode() -> None:
    state = first_state(START, NOW)
    assert state.start == START
    assert state.mode is FIRST_MODE is Mode.SAFE
    assert not state.is_initialized
    assert (state.faults, state.last_fault, state.last_serious_fault) == ((), 0, 0)
    assert (state.mode_since, state.cleared_at) == (NOW, NOW)


def prove_a_fault_ends_what_the_table_says(mode: Mode) -> None:
    for kind, is_initialized in product(KINDS, BOTH):
        new, again = (Event.NEW_OTHER_FAULT, Event.LISTED_FAULT)
        if isinstance(kind, Danger):
            new, again = (Event.DANGER, Event.DANGER)
        elif isinstance(kind, GimbalFault):
            new = Event.NEW_GIMBAL_FAULT
        state = replace(state_in(mode), is_initialized=is_initialized)
        listed = with_faults(state, kind)
        for before, event in ((state, new), (listed, again)):
            after = note_fault(before, kind, "it failed", NOW)
            assert after.mode is next_mode(mode, event)
            assert after.is_initialized == is_initialized
            assert after.mode is mode or (after.mode_order, after.step) == (None, None)


def prove_a_finished_task_leads_to_safe_mode(mode: Mode) -> None:
    for was_initialized in BOTH:
        before = replace(state_in(mode), is_initialized=was_initialized)
        after = end_task(before, NOW)
        has_task = mode in {Mode.INITIALIZATION, Mode.DIAGNOSIS}
        assert after.mode is (Mode.SAFE if has_task else mode)
        assert after.is_initialized == (was_initialized or mode is Mode.INITIALIZATION)


def prove_a_kind_is_listed_once_and_only_a_danger_gets_a_new_number() -> None:
    for kinds in product(KINDS, repeat=3):
        state = state_in(Mode.SAFE)
        for kind in kinds:
            before = state
            state = note_fault(before, kind, "it failed", NOW)
            is_new = isinstance(kind, Danger) or kind not in {f.kind for f in before.faults}
            is_serious = is_new and not isinstance(kind, OtherFault)
            assert state.last_fault == before.last_fault + (1 if is_new else 0)
            newest_serious = state.last_fault if is_serious else before.last_serious_fault
            assert state.last_serious_fault == newest_serious
            assert not is_new or state.faults[-1].kind == kind
            assert not is_new or state.faults[-1].number == state.last_fault
        numbers = [fault.number for fault in state.faults]
        assert numbers == sorted(set(numbers))
        assert {fault.kind: fault.count for fault in state.faults} == Counter(kinds)


def prove_a_valid_order_begins_what_the_table_says(mode: Mode, order: Order) -> None:
    before = with_faults(state_in(mode), *KINDS)
    request = request_for(order, before)
    after, reply = handle_order(before, request, ready_for(order), NOW)
    goal = GOALS.get(order, Mode.DIAGNOSIS)
    events = {
        Mode.INITIALIZATION: Event.ORDER_INITIALIZATION,
        Mode.STANDBY: Event.ORDER_STANDBY,
        Mode.STOW: Event.ORDER_STOW,
        Mode.OBSERVING: Event.ORDER_OBSERVE,
        Mode.DIAGNOSIS: Event.ORDER_DIAGNOSIS,
    }
    wanted = next_mode(mode, events[goal])
    assert reply.number == after.last_order == NEXT_ORDER
    assert is_refused(reply) == (wanted is None)
    if wanted is None or (mode is goal and goal is not Mode.STOW):
        assert is_unchanged(before, after)
        return
    kept = set(KINDS)
    if order is Order.OBSERVE:
        kept = set[FaultKind]()
    elif order in CLEARS_THE_GIMBAL:
        kept = set(OtherFault)
    assert {fault.kind for fault in after.faults} == kept
    command = request.command
    expected = replace(
        before,
        mode=wanted,
        mode_since=NOW,
        mode_order=NEXT_ORDER,
        step=command.step if isinstance(command, Diagnose) else None,
        faults=after.faults,
        cleared_at=NOW if order is Order.OBSERVE else BEGAN,
    )
    assert is_unchanged(expected, after)


def prove_the_order_for_safe_mode_always_works(mode: Mode, number: int) -> None:
    for is_initialized in BOTH:
        before = replace(with_faults(state_in(mode), *KINDS), is_initialized=is_initialized)
        readiness = Readiness(knows_position=False, settings_digest=None, limits=LIMITS)
        stop = ModeRequest(number=number, command=STOP)
        after, reply = handle_order(before, stop, readiness, NOW)
        assert after.mode is Mode.SAFE
        assert not is_refused(reply)
        assert after.last_order == max(number, LAST_ORDER)
        assert after.faults == before.faults
        assert after.is_initialized == is_initialized


def prove_the_order_for_safe_mode_wins_its_step(mode: Mode, order: Order) -> None:
    for comes_first in BOTH:
        before = with_faults(state_in(mode), *KINDS)
        other = request_for(order, before, number=NEXT_ORDER + (1 if comes_first else 0))
        stop = ModeRequest(number=NEXT_ORDER + (0 if comes_first else 1), command=STOP)
        requests = (stop, other) if comes_first else (other, stop)
        after, replies = handle_orders(before, requests, ready_for(order), NOW)
        alone, _ = handle_order(before, stop, ready_for(order), NOW)
        assert replace(after, last_order=alone.last_order) == alone
        assert after.mode is Mode.SAFE
        assert after.last_order == NEXT_ORDER + 1
        assert [reply.number for reply in replies] == [item.number for item in requests]
        assert [is_refused(reply) for reply in replies] == [item is other for item in requests]


def prove_other_orders_of_a_step_are_handled_in_turn(first: Order, second: Order) -> None:
    before = state_in(Mode.SAFE)
    requests = (request_for(first, before), request_for(second, before, number=NEXT_ORDER + 1))
    readiness = ready_for(first)
    between, one = handle_order(before, requests[0], readiness, NOW)
    after, other = handle_order(between, requests[1], readiness, NOW)
    assert handle_orders(before, requests, readiness, NOW) == (after, (one, other))
    assert handle_orders(before, (), readiness, NOW) == (before, ())


def prove_an_order_for_another_start_changes_nothing(mode: Mode, order: Order) -> None:
    for last_order in (None, LAST_ORDER):
        before = with_faults(replace(state_in(mode), last_order=last_order), *KINDS)
        request = request_for(order, before, start=OTHER_START)
        after, reply = handle_order(before, request, ready_for(order), NOW)
        assert is_refused(reply)
        assert is_unchanged(before, after)
        assert after.last_order == NEXT_ORDER


def prove_an_order_counts_only_if_none_came_later(order: Order, number: int, last: int) -> None:
    before = with_faults(replace(state_in(Mode.SAFE), last_order=last), GimbalFault.MOTOR_OFF)
    request = request_for(order, before, number=number)
    after, reply = handle_order(before, request, ready_for(order), NOW)
    assert is_refused(reply) == is_unchanged(before, after) == (number <= last)
    assert after.last_order == max(number, last)


def prove_an_order_counts_only_if_its_sender_knew_the_faults(order: Order, seen: int) -> None:
    for kind in KINDS:
        before = with_faults(state_in(Mode.SAFE), OtherFault.CAMERA, GimbalFault.MOTOR_OFF, kind)
        matters = before.last_fault
        if order is Order.STOW:
            matters = 2 if kind in HARMLESS else 3
        request = request_for(order, before, seen=seen)
        after, reply = handle_order(before, request, ready_for(order), NOW)
        is_known = matters <= seen <= before.last_fault
        assert is_refused(reply) == is_unchanged(before, after) == (not is_known)


def prove_a_cleared_list_hides_no_fault(clearing: Order, order: Order) -> None:
    for harmless, serious in product(OtherFault, (*Danger, *GimbalFault)):
        noted = with_faults(state_in(Mode.SAFE), harmless, serious)
        begun, _ = handle_order(noted, request_for(clearing, noted), ready_for(clearing), NOW)
        assert (begun.last_fault, begun.last_serious_fault) == (2, 2)
        cleared = replace(begun, mode=Mode.SAFE)
        for seen in range(4):
            late = request_for(order, cleared, number=NEXT_ORDER + 1, seen=seen)
            _, reply = handle_order(cleared, late, ready_for(order), NOW)
            assert is_refused(reply) == (seen != 2)


def prove_observing_needs_a_position_and_the_named_settings() -> None:
    for is_initialized, knows_position, is_alive, has_named_settings in product(BOTH, repeat=4):
        before = replace(state_in(Mode.SAFE), is_initialized=is_initialized)
        digest = DIGEST if has_named_settings else "another digest"
        readiness = Readiness(
            knows_position=knows_position,
            settings_digest=digest if is_alive else None,
            limits=LIMITS,
        )
        after, reply = handle_order(before, request_for(Order.OBSERVE, before), readiness, NOW)
        has_all = is_initialized and knows_position and is_alive and has_named_settings
        assert is_refused(reply) == (not has_all)
        assert after.mode is (Mode.OBSERVING if has_all else Mode.SAFE)


def prove_a_diagnosis_needs_an_initialization(order: Order) -> None:
    for is_initialized, knows_position in product(BOTH, repeat=2):
        before = replace(state_in(Mode.SAFE), is_initialized=is_initialized)
        readiness = replace(ready_for(order), knows_position=knows_position, settings_digest=None)
        _, reply = handle_order(before, request_for(order, before), readiness, NOW)
        has_position = {Order.MOVE: knows_position, Order.SEARCH: not knows_position}
        if order in {Order.MOVE, Order.SEARCH, Order.IMAGES}:
            assert is_refused(reply) == (not (is_initialized and has_position.get(order, True)))
        elif order is not Order.OBSERVE:
            assert not is_refused(reply)


def prove_a_slow_movement_ends_within_the_range(angle: Radians) -> None:
    before = state_in(Mode.SAFE)
    step = SlowMove(off_nadir_angle=angle)
    command = Diagnose(known=Knowledge(start=START, fault_number=0), step=step)
    request = ModeRequest(number=NEXT_ORDER, command=command)
    after, reply = handle_order(before, request, ready_for(Order.MOVE), NOW)
    assert is_refused(reply) == (not LIMITS.lowest <= angle <= LIMITS.highest)
    assert after.mode is (Mode.SAFE if is_refused(reply) else Mode.DIAGNOSIS)


def prove_a_diagnosis_takes_at_least_one_image(count: int) -> None:
    before = state_in(Mode.SAFE)
    known = Knowledge(start=START, fault_number=0)
    command = Diagnose(known=known, step=TakeRawImages(count=count))
    request = ModeRequest(number=NEXT_ORDER, command=command)
    _, reply = handle_order(before, request, ready_for(Order.IMAGES), NOW)
    assert is_refused(reply) == (count < 1)


def prove_a_notice_from_before_observing_changes_nothing(kind: OtherFault) -> None:
    waiting = state_in(Mode.SAFE)
    order = request_for(Order.OBSERVE, waiting)
    observing, _ = handle_order(waiting, order, ready_for(Order.OBSERVE), NOW)
    late, later = Seconds(1.0), Seconds(300.0)
    for noticed_at in (BEGAN, NOW - late, NOW, NOW + late):
        after = hear_notice(observing, notice_of(kind, noticed_at), later)
        if noticed_at < NOW:
            assert after == observing
        else:
            assert after == note_fault(observing, kind, "it failed", later)
            assert after.mode is Mode.SAFE


def prove_a_notice_that_comes_twice_counts_once(mode: Mode, kind: OtherFault) -> None:
    before = replace(state_in(mode), cleared_at=BEGAN)
    assert hear_notice(before, notice_of(kind, BEGAN - Seconds(1.0)), NOW) == before
    listed = hear_notice(before, notice_of(kind, BEGAN), NOW)
    assert [(fault.kind, fault.count) for fault in listed.faults] == [(kind, 1)]
    assert hear_notice(listed, notice_of(kind, BEGAN), NOW) == listed
    again = hear_notice(listed, notice_of(kind, NOW + Seconds(1.0)), NOW + Seconds(2.0))
    assert [(fault.kind, fault.count) for fault in again.faults] == [(kind, 2)]
