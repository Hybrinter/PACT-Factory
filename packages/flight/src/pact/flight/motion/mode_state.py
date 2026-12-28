"""The mode, the list of faults, and which orders count: all that `motion` remembers for these.

The functions here only work out the next state. They touch no device and read no clock.
"""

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
        last_observe_order: The number of the last order that began observing, or nothing.
        last_reply: The answer to the order handled last, or nothing.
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
    last_observe_order: int | None
    last_reply: CommandReply | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Readiness:
    """What some orders need, as just measured.

    Attributes:
        knows_position: Whether the gimbal has found its reference.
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
        last_observe_order=None,
        last_reply=None,
    )


def _follow(state: ModeState, event: Event, uptime: Seconds) -> ModeState:
    """Apply an event that is not an order. It can only keep the mode or lead to safe mode."""
    if next_mode(state.mode, event) == state.mode:
        return state
    return replace(state, mode=Mode.SAFE, mode_since=uptime, mode_order=None, step=None)


def note_fault(state: ModeState, kind: FaultKind, text: str, uptime: Seconds) -> ModeState:
    """Put a fault on the list and end the mode if it matters to it (SAF-010).

    Call it once each time a fault begins, and not again while it lasts.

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
        last_fault=max(state.last_fault, number),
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
        The same state if the sender did not know the order that last cleared such faults. If the
        fault is still there, it sends another notice.
    """
    cleared_by = state.last_observe_order
    if cleared_by is not None and (notice.last_order is None or notice.last_order < cleared_by):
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
        return "a later order has come before this one"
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


def _answer(state: ModeState, number: int, refusal: str) -> ModeState:
    """Remember an order and its reply."""
    outcome = Outcome.REFUSED if refusal else Outcome.DONE
    return replace(
        _outdate(state, number),
        last_reply=CommandReply(number=number, outcome=outcome, reason=refusal),
    )


def handle_order(
    state: ModeState, request: ModeRequest, readiness: Readiness, uptime: Seconds
) -> ModeState:
    """Carry out one order for a mode, or refuse it.

    Args:
        state: Before the order, with every fault noted that is known by now.
        request: From the courier.
        readiness: As just measured.
        uptime: The present, since the computer started.

    Returns:
        A state whose `last_reply` answers the order. The order for safe mode is never refused. An
        order for the present mode changes nothing else, except that a stow begins anew.
    """
    objection = _objection(state, request, readiness)
    event = Event.ORDER_NOT_VALID if objection else _event_of(request.command)
    goal = next_mode(state.mode, event)
    if goal is None:
        why = objection or f"the order is not possible in this mode: {state.mode}"
        return _answer(state, request.number, why)
    answered = _answer(state, request.number, "")
    if goal is state.mode and goal is not Mode.STOW:
        return answered
    command = request.command
    is_observing = goal is Mode.OBSERVING
    return replace(
        answered,
        mode=goal,
        mode_since=uptime,
        mode_order=request.number,
        step=command.step if isinstance(command, Diagnose) else None,
        faults=_left_by(command, state.faults),
        last_observe_order=request.number if is_observing else state.last_observe_order,
    )


def handle_orders(
    state: ModeState, requests: tuple[ModeRequest, ...], readiness: Readiness, uptime: Seconds
) -> ModeState:
    """Handle all orders of one step. One for safe mode wins against all others.

    The gimbal is then told to stop before anything else can begin.

    Args:
        state: Before the orders, with every fault noted that is known by now.
        requests: Oldest first; often none.
        readiness: As just measured.
        uptime: The present, since the computer started.

    Returns:
        The state after them. If there was an order for safe mode, the others changed nothing and
        are outdated, whatever their numbers. `last_reply` answers only the order handled last.
    """
    stops = tuple(item for item in requests if isinstance(item.command, EnterSafeMode))
    for request in stops or requests:
        state = handle_order(state, request, readiness, uptime)
    for request in requests:
        state = _outdate(state, request.number)
    return state
