"""The mode, the list of faults, and which orders count: all that `motion` remembers for these.

The functions here only work out the next state. They touch no device and read no clock.
"""

import math
from dataclasses import dataclass, replace

from pact.common.contracts.commands import (
    CommandReply,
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
from pact.common.contracts.health import (
    Danger,
    FaultKind,
    GimbalFault,
    ListedFault,
    Mode,
    OtherFault,
)
from pact.common.contracts.messages import FaultNotice, ModeRequest
from pact.common.contracts.units import Seconds
from pact.flight.motion.limits import Limits
from pact.flight.motion.modes import FIRST_MODE, Event, next_mode

NEVER = Seconds(-math.inf)


@dataclass(frozen=True, slots=True, kw_only=True)
class ModeState:
    """Everything that decides the mode, apart from the present state of the devices.

    Attributes:
        start: The random identifier of this start of `motion`.
        mode: The present one.
        mode_since: When it began.
        mode_order: The number of the order that began it, or nothing if none did.
        step: What to do in a diagnosis; nothing in the other modes.
        is_initialized: Whether an initialization has been completed since the start.
        faults: The list, lowest number first, each kind once (SAF-016).
        last_fault: The highest number given so far. It never falls, even if the list is cleared.
        last_serious_fault: The same, counting only dangers and faults of the gimbal.
        last_order: The highest number of all orders so far, refused ones included, or nothing.
        cleared_at: When observing last began, which clears all faults, or else when `motion` did.
    """

    start: str
    mode: Mode
    mode_since: Seconds
    mode_order: int | None
    step: DiagnosisStep | None
    is_initialized: bool
    faults: tuple[ListedFault, ...]
    last_fault: int
    last_serious_fault: int
    last_order: int | None
    cleared_at: Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class Readiness:
    """What some orders need.

    Attributes:
        knows_position: Whether the gimbal knew its angle when it last answered.
        settings_digest: That of the observer, or nothing if the observer is silent.
        limits: Those of the gimbal.
    """

    knows_position: bool
    settings_digest: str | None
    limits: Limits


def first_state(start: str, uptime: Seconds) -> ModeState:
    """Begin in safe mode, with an empty list (SAF-001).

    Args:
        start: A random identifier that no earlier start had.
        uptime: The present, since the computer started.

    Returns:
        A state that only an order from the ground can lead out of safe mode.
    """
    return ModeState(
        start=start,
        mode=FIRST_MODE,
        mode_since=uptime,
        mode_order=None,
        step=None,
        is_initialized=False,
        faults=(),
        last_fault=0,
        last_serious_fault=0,
        last_order=None,
        cleared_at=uptime,
    )


def _follow(state: ModeState, event: Event, uptime: Seconds) -> ModeState:
    """Apply an event that is not an order. It can only keep the mode or lead to safe mode."""
    if next_mode(state.mode, event) == state.mode:
        return state
    return replace(state, mode=Mode.SAFE, mode_since=uptime, mode_order=None, step=None)


def note_fault(state: ModeState, kind: FaultKind, text: str, uptime: Seconds) -> ModeState:
    """Put a fault on the list and end the mode if it matters to it (SAF-010).

    Call it once each time a fault begins. While it lasts, call it again only if an order has
    cleared it from the list.

    Args:
        state: Before the fault.
        kind: What failed.
        text: One sentence for the operator.
        uptime: The present, since the computer started.

    Returns:
        The state with the fault. A kind that is on the list already is only counted, except a
        danger, which gets a new number every time.
    """
    listed = next((fault for fault in state.faults if fault.kind == kind), None)
    is_new = listed is None or isinstance(kind, Danger)
    number = state.last_fault + 1 if is_new else listed.number
    entry = ListedFault(
        number=number,
        kind=kind,
        first_noticed=uptime if listed is None else listed.first_noticed,
        last_noticed=uptime,
        count=1 if listed is None else listed.count + 1,
        text=text,
    )
    others = tuple(fault for fault in state.faults if fault.kind != kind)
    match kind:
        case Danger():
            event = Event.DANGER
        case GimbalFault():
            event = Event.NEW_GIMBAL_FAULT
        case OtherFault():
            event = Event.NEW_OTHER_FAULT
    is_serious = is_new and not isinstance(kind, OtherFault)
    noted = replace(
        state,
        faults=tuple(sorted((*others, entry), key=lambda fault: fault.number)),
        last_fault=number if is_new else state.last_fault,
        last_serious_fault=number if is_serious else state.last_serious_fault,
    )
    return _follow(noted, event if is_new else Event.LISTED_FAULT, uptime)


def hear_notice(state: ModeState, notice: FaultNotice, uptime: Seconds) -> ModeState:
    """Take over a fault that the observer or the courier noticed.

    Args:
        state: Before the notice.
        notice: As received.
        uptime: The present, since the computer started.

    Returns:
        The same state if the notice is older than the list, or tells of a fault that is on the
        list already and has not happened again. If a fault that was cleared is still there, the
        sender finds it again and sends another notice.
    """
    listed = (fault.last_noticed for fault in state.faults if fault.kind == notice.kind)
    if notice.noticed_at < state.cleared_at or notice.noticed_at <= max(listed, default=NEVER):
        return state
    return note_fault(state, notice.kind, notice.text, uptime)


def end_task(state: ModeState, uptime: Seconds) -> ModeState:
    """End an initialization or a diagnosis, because it is finished or its time is up.

    Args:
        state: In any mode.
        uptime: The present, since the computer started.

    Returns:
        Safe mode. An initialization then counts as completed, even with faults on the list. In the
        other modes, the same state.
    """
    if state.mode is Mode.INITIALIZATION:
        return _follow(replace(state, is_initialized=True), Event.CHECKS_OVER, uptime)
    return _follow(state, Event.DIAGNOSIS_OVER, uptime)


def _event_of(command: ModeCommand) -> Event:
    """Name the event that a valid order is."""
    match command:
        case EnterSafeMode():
            return Event.ORDER_SAFE
        case Initialize():
            return Event.ORDER_INITIALIZATION
        case EnterStandby():
            return Event.ORDER_STANDBY
        case Stow():
            return Event.ORDER_STOW
        case Observe():
            return Event.ORDER_OBSERVE
        case Diagnose():
            return Event.ORDER_DIAGNOSIS


def _doubt(state: ModeState, number: int, known: Knowledge, newest_fault: int) -> str:
    """Say why the sender of an order did not know the situation; empty if it did (SAF-013)."""
    if known.start != state.start:
        return "the order is meant for another start of the payload"
    if state.last_order is not None and number <= state.last_order:
        return "this order or a later one has come before"
    if known.fault_number > state.last_fault:
        return "the order names a fault that has not happened"
    if known.fault_number < newest_fault:
        return "there is a newer fault than the order names"
    return ""


def _lack_of_step(step: DiagnosisStep, readiness: Readiness) -> str:
    """Say what is missing for the one step of a diagnosis; empty if nothing is."""
    limits = readiness.limits
    match step:
        case SlowMove() if not readiness.knows_position:
            return "the position of the gimbal is not known"
        case SlowMove() if not limits.lowest <= step.off_nadir_angle <= limits.highest:
            return "the angle is outside the range of the gimbal"
        case FindReference() if readiness.knows_position:
            return "the position of the gimbal is known already"
        case TakeRawImages() if step.count < 1:
            return "there is no image to take"
        case _:
            return ""


def _lack(state: ModeState, command: ModeCommand, readiness: Readiness) -> str:
    """Say what is missing for an order; empty if nothing is."""
    if not isinstance(command, Observe | Diagnose):
        return ""
    if not state.is_initialized:
        return "no initialization has been completed since the start"
    if isinstance(command, Diagnose):
        return _lack_of_step(command.step, readiness)
    if not readiness.knows_position:
        return "the position of the gimbal is not known"
    if command.settings_digest != readiness.settings_digest:
        return "the observer is silent or uses other settings"
    return ""


def _objection(state: ModeState, request: ModeRequest, readiness: Readiness) -> str:
    """Say why an order has to be refused; empty if it is valid."""
    command = request.command
    if isinstance(command, EnterSafeMode):
        return ""
    is_stow = isinstance(command, Stow)
    newest_fault = state.last_serious_fault if is_stow else state.last_fault
    doubt = _doubt(state, request.number, command.known, newest_fault)
    return doubt or _lack(state, command, readiness)


def _left_by(command: ModeCommand, faults: tuple[ListedFault, ...]) -> tuple[ListedFault, ...]:
    """Clear the list as far as an order does when it begins its mode (SAF-016)."""
    match command:
        case Observe():
            return ()
        case Stow() | Initialize() | Diagnose(step=SlowMove() | FindReference()):
            return tuple(fault for fault in faults if isinstance(fault.kind, OtherFault))
        case _:
            return faults


def _outdate(state: ModeState, number: int) -> ModeState:
    """Make every order up to this number outdated. Even a refused order does so."""
    newest = number if state.last_order is None else max(state.last_order, number)
    return replace(state, last_order=newest)


def _reply(number: int, refusal: str) -> CommandReply:
    """Answer an order; an empty refusal means that it was carried out."""
    outcome = Outcome.REFUSED if refusal else Outcome.DONE
    return CommandReply(number=number, outcome=outcome, reason=refusal)


def handle_order(
    state: ModeState, request: ModeRequest, readiness: Readiness, uptime: Seconds
) -> tuple[ModeState, CommandReply]:
    """Carry out one order for a mode, or refuse it.

    Args:
        state: Before the order, with every fault noted that is known by now.
        request: From the courier.
        readiness: What orders may need.
        uptime: The present, since the computer started.

    Returns:
        The state after the order, and the reply. The order for safe mode is never refused. A
        refused order, or one for the present mode, changes nothing but `last_order`, except that a
        stow ordered during a stow begins anew.
    """
    known = _outdate(state, request.number)
    objection = _objection(state, request, readiness)
    event = Event.ORDER_NOT_VALID if objection else _event_of(request.command)
    goal = next_mode(state.mode, event)
    if goal is None:
        why = objection or f"the order is not possible in this mode: {state.mode}"
        return known, _reply(request.number, why)
    if goal is state.mode and goal is not Mode.STOW:
        return known, _reply(request.number, "")
    command = request.command
    begun = replace(
        known,
        mode=goal,
        mode_since=uptime,
        mode_order=request.number,
        step=command.step if isinstance(command, Diagnose) else None,
        faults=_left_by(command, state.faults),
        cleared_at=uptime if goal is Mode.OBSERVING else state.cleared_at,
    )
    return begun, _reply(request.number, "")


def handle_orders(
    state: ModeState, requests: tuple[ModeRequest, ...], readiness: Readiness, uptime: Seconds
) -> tuple[ModeState, tuple[CommandReply, ...]]:
    """Handle all orders of one step. One for safe mode wins against all others.

    The gimbal is then told to stop before anything else can begin.

    Args:
        state: Before the orders, with every fault noted that is known by now.
        requests: Oldest first; often none.
        readiness: What orders may need.
        uptime: The present, since the computer started.

    Returns:
        The state after them, and one reply for each. If there was an order for safe mode, all
        others are refused, whatever their numbers.
    """
    has_stop = any(isinstance(request.command, EnterSafeMode) for request in requests)
    replies: list[CommandReply] = []
    for request in requests:
        if has_stop and not isinstance(request.command, EnterSafeMode):
            state = _outdate(state, request.number)
            reply = _reply(request.number, "an order for safe mode came at the same time")
        else:
            state, reply = handle_order(state, request, readiness, uptime)
        replies.append(reply)
    return state, tuple(replies)
