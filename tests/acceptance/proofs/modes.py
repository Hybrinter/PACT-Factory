"""The code follows the owner's table of modes, `modes.toml`, in every cell (SAF-020).

The other claims are about the list of faults and about which orders count (SAF-010, 013, 016).
"""

import math
import tomllib
from dataclasses import replace
from enum import Enum
from itertools import product
from pathlib import Path

from pact.common.contracts.commands import (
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
    order: Order, state: ModeState, *, start: str = START, number: int = NEXT_ORDER, seen: int = -1
) -> ModeRequest:
    fault_number = state.last_fault if seen < 0 else seen
    known = Knowledge(start=start, fault_number=fault_number)
    return ModeRequest(number=number, command=command_for(order, known))


def ready_for(order: Order) -> Readiness:
    knows_position = order is not Order.SEARCH
    return Readiness(knows_position=knows_position, settings_digest=DIGEST, limits=LIMITS)


def state_in(mode: Mode) -> ModeState:
    fresh = first_state(START, BEGAN)
    return replace(fresh, mode=mode, is_initialized=True, last_order=LAST_ORDER)


def with_faults(state: ModeState, *kinds: FaultKind) -> ModeState:
    mode = state.mode
    for kind in kinds:
        state = note_fault(state, kind, "it failed", BEGAN)
    return replace(state, mode=mode)


def is_refused(state: ModeState) -> bool:
    reply = state.last_reply
    assert reply is not None
    return reply.outcome is Outcome.REFUSED and reply.reason != ""


def prove_the_code_follows_every_cell_of_the_table(mode: Mode, event: Event) -> None:
    assert set(TABLE) == {str(row) for row in Event}
    assert set(TABLE[event]) == {str(column) for column in Mode} | TEXTS
    cell = TABLE[event][mode]
    wanted = {"stays": mode, "refused": None}
    assert next_mode(mode, event) is (wanted[cell] if cell in wanted else Mode(cell))


def prove_every_start_leads_to_safe_mode() -> None:
    state = first_state(START, NOW)
    assert state.mode is FIRST_MODE is Mode.SAFE
    assert not state.is_initialized
    assert state.faults == ()


def prove_a_fault_ends_what_the_table_says(mode: Mode) -> None:
    for kind in KINDS:
        new, again = (Event.NEW_OTHER_FAULT, Event.LISTED_FAULT)
        if isinstance(kind, Danger):
            new, again = (Event.DANGER, Event.DANGER)
        elif isinstance(kind, GimbalFault):
            new = Event.NEW_GIMBAL_FAULT
        state = state_in(mode)
        assert note_fault(state, kind, "it failed", NOW).mode is next_mode(mode, new)
        listed = with_faults(state, kind)
        assert note_fault(listed, kind, "it failed", NOW).mode is next_mode(mode, again)


def prove_a_finished_task_leads_to_safe_mode(mode: Mode) -> None:
    for was_initialized in BOTH:
        before = replace(state_in(mode), is_initialized=was_initialized)
        after = end_task(before, NOW)
        has_task = mode in {Mode.INITIALIZATION, Mode.DIAGNOSIS}
        assert after.mode is (Mode.SAFE if has_task else mode)
        assert after.is_initialized == (was_initialized or mode is Mode.INITIALIZATION)


def prove_a_kind_is_listed_once_and_only_a_danger_gets_a_new_number() -> None:
    for first in KINDS:
        for second in KINDS:
            state = with_faults(state_in(Mode.SAFE), first, second, first)
            numbers = [fault.number for fault in state.faults]
            assert numbers == sorted(set(numbers))
            assert {fault.kind for fault in state.faults} == {first, second}
            assert len(numbers) == len({first, second})
            assert state.last_fault == max(numbers)
            entry = next(fault for fault in state.faults if fault.kind == first)
            assert entry.count == (2 if first != second else 3)
            is_danger = isinstance(first, Danger)
            assert (entry.number == 1) == (not is_danger)


def prove_a_valid_order_begins_what_the_table_says(mode: Mode, order: Order) -> None:
    before = with_faults(state_in(mode), *KINDS)
    after = handle_order(before, request_for(order, before), ready_for(order), NOW)
    goal = GOALS.get(order, Mode.DIAGNOSIS)
    events = {
        Mode.INITIALIZATION: Event.ORDER_INITIALIZATION,
        Mode.STANDBY: Event.ORDER_STANDBY,
        Mode.STOW: Event.ORDER_STOW,
        Mode.OBSERVING: Event.ORDER_OBSERVE,
        Mode.DIAGNOSIS: Event.ORDER_DIAGNOSIS,
    }
    wanted = next_mode(mode, events[goal])
    assert after.last_order == NEXT_ORDER
    assert is_refused(after) == (wanted is None)
    assert after.mode is (mode if wanted is None else wanted)
    has_begun = after.mode_order == NEXT_ORDER
    assert has_begun == (wanted is not None and (mode is not goal or goal is Mode.STOW))
    kept = {fault.kind for fault in after.faults}
    if has_begun and order is Order.OBSERVE:
        assert kept == set[FaultKind]()
    elif has_begun and order in CLEARS_THE_GIMBAL:
        assert kept == set(OtherFault)
    else:
        assert kept == set(KINDS)


def prove_the_order_for_safe_mode_always_works(mode: Mode, number: int) -> None:
    before = with_faults(state_in(mode), *KINDS)
    readiness = Readiness(knows_position=False, settings_digest=None, limits=LIMITS)
    stop = ModeRequest(number=number, command=EnterSafeMode())
    after = handle_order(before, stop, readiness, NOW)
    assert after.mode is Mode.SAFE
    assert not is_refused(after)
    assert after.last_order == max(number, LAST_ORDER)
    assert after.faults == before.faults


def prove_the_order_for_safe_mode_wins_its_step(mode: Mode, order: Order) -> None:
    for comes_first in BOTH:
        before = state_in(mode)
        other = request_for(order, before, number=NEXT_ORDER + (1 if comes_first else 0))
        stop = ModeRequest(number=NEXT_ORDER + (0 if comes_first else 1), command=EnterSafeMode())
        requests = (stop, other) if comes_first else (other, stop)
        after = handle_orders(before, requests, ready_for(order), NOW)
        assert after.mode is Mode.SAFE
        assert after.last_order == NEXT_ORDER + 1
        assert after.last_reply is not None
        assert after.last_reply.number == stop.number
        assert after.last_reply.outcome is Outcome.DONE


def prove_an_order_for_another_start_changes_no_mode(mode: Mode, order: Order) -> None:
    before = state_in(mode)
    request = request_for(order, before, start=OTHER_START)
    after = handle_order(before, request, ready_for(order), NOW)
    assert after.mode is mode
    assert is_refused(after)


def prove_an_order_counts_only_if_none_came_later(order: Order, number: int, last: int) -> None:
    before = replace(state_in(Mode.SAFE), last_order=last)
    request = request_for(order, before, number=number)
    after = handle_order(before, request, ready_for(order), NOW)
    assert is_refused(after) == (number <= last)
    assert (after.mode is Mode.SAFE) == (number <= last)
    assert after.last_order == max(number, last)


def prove_an_order_counts_only_if_its_sender_knew_the_faults(order: Order, seen: int) -> None:
    if seen < 0:
        return
    for kind in KINDS:
        before = with_faults(state_in(Mode.SAFE), OtherFault.CAMERA, GimbalFault.MOTOR_OFF, kind)
        matters = before.last_fault
        if order is Order.STOW:
            serious = (f.number for f in before.faults if not isinstance(f.kind, OtherFault))
            matters = max(serious)
        request = request_for(order, before, seen=seen)
        after = handle_order(before, request, ready_for(order), NOW)
        assert is_refused(after) == (not matters <= seen <= before.last_fault)


def prove_a_cleared_list_hides_no_fault(kind: OtherFault, order: Order) -> None:
    for serious in (*Danger, *GimbalFault):
        noted = with_faults(state_in(Mode.SAFE), kind, serious)
        observe = request_for(Order.OBSERVE, noted)
        cleared = replace(
            handle_order(noted, observe, ready_for(Order.OBSERVE), NOW), mode=Mode.SAFE
        )
        assert cleared.faults == ()
        late = request_for(order, cleared, number=NEXT_ORDER + 1, seen=1)
        assert is_refused(handle_order(cleared, late, ready_for(order), NOW))


def prove_observing_needs_a_position_and_the_named_settings() -> None:
    for is_initialized, knows_position, is_alive, has_named_settings in product(BOTH, repeat=4):
        before = replace(state_in(Mode.SAFE), is_initialized=is_initialized)
        digest = DIGEST if has_named_settings else "another digest"
        readiness = Readiness(
            knows_position=knows_position,
            settings_digest=digest if is_alive else None,
            limits=LIMITS,
        )
        after = handle_order(before, request_for(Order.OBSERVE, before), readiness, NOW)
        has_all = is_initialized and knows_position and is_alive and has_named_settings
        assert is_refused(after) == (not has_all)
        assert after.mode is (Mode.OBSERVING if has_all else Mode.SAFE)


def prove_a_diagnosis_needs_an_initialization(order: Order) -> None:
    for is_initialized, knows_position in product(BOTH, repeat=2):
        before = replace(state_in(Mode.SAFE), is_initialized=is_initialized)
        readiness = replace(ready_for(order), knows_position=knows_position, settings_digest=None)
        after = handle_order(before, request_for(order, before), readiness, NOW)
        has_position = {Order.MOVE: knows_position, Order.SEARCH: not knows_position}
        if order in {Order.MOVE, Order.SEARCH, Order.IMAGES}:
            assert is_refused(after) == (not (is_initialized and has_position.get(order, True)))
        elif order is not Order.OBSERVE:
            assert not is_refused(after)


def prove_a_slow_movement_ends_within_the_range(angle: Radians) -> None:
    before = state_in(Mode.SAFE)
    known = Knowledge(start=START, fault_number=0)
    command = Diagnose(known=known, step=SlowMove(off_nadir_angle=angle))
    request = ModeRequest(number=NEXT_ORDER, command=command)
    after = handle_order(before, request, ready_for(Order.MOVE), NOW)
    assert is_refused(after) == (not LIMITS.lowest <= angle <= LIMITS.highest)


def prove_an_outdated_notice_changes_nothing(kind: OtherFault, seen: int, cleared_by: int) -> None:
    before = replace(state_in(Mode.OBSERVING), last_observe_order=cleared_by)
    after = hear_notice(before, FaultNotice(kind=kind, text="", last_order=seen), NOW)
    if seen < cleared_by:
        assert after == before
    else:
        assert after.mode is Mode.SAFE
        assert [fault.kind for fault in after.faults] == [kind]
    unaware = hear_notice(before, FaultNotice(kind=kind, text="", last_order=None), NOW)
    assert unaware == before
