"""The program that runs `motion`: many short steps, each of which reads, decides and orders."""

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

from pact.common.contracts.commands import CommandReply, Outcome
from pact.common.contracts.devices import Clock, DeviceError, Gimbal
from pact.common.contracts.health import (
    Danger,
    FaultKind,
    GimbalFault,
    Mode,
    OtherFault,
    Problem,
    Process,
)
from pact.common.contracts.messages import (
    FaultNotice,
    GroundContact,
    LastAngle,
    ModeRequest,
    MotionReport,
    ObserverReady,
    PointingRequest,
    TaskFinished,
)
from pact.common.contracts.units import Radians, Seconds
from pact.common.fixed_values import MAX_GIMBAL_DIAGNOSIS_RATE, MAX_GIMBAL_SEARCH_RATE
from pact.flight.motion.deadman_timer import contact_time_left
from pact.flight.motion.limits import Limits, Move, limit_move
from pact.flight.motion.mode_state import (
    ModeState,
    Readiness,
    end_task,
    first_state,
    handle_orders,
    hear_notice,
    note_fault,
)
from pact.flight.motion.stow import is_at_stow, plan_stow
from pact.flight.motion.task import (
    is_over,
    may_search,
    new_task,
    note_angles,
    overdue,
    target_of,
    which_search,
)
from pact.flight.motion.watch import (
    SEARCHES,
    FaultLimits,
    Order,
    Reading,
    first_watch,
    forgive,
    has_drifted,
    note_failure,
    note_success,
    read,
    rest_anew,
    take_reading,
)

type MotionInput = (
    ModeRequest
    | GroundContact
    | PointingRequest
    | FaultNotice
    | ObserverReady
    | TaskFinished
    | LastAngle
)
type MotionMessage = MotionReport | CommandReply

RESTING = frozenset({Mode.SAFE, Mode.STANDBY, Mode.OBSERVING})


@dataclass(frozen=True, slots=True, kw_only=True)
class MotionDevices:
    """All that `motion` uses from outside, with what is known about it.

    Attributes:
        gimbal: Nobody else may use it.
        clock: Real or simulated.
        limits: How the gimbal may turn.
        fault_limits: What counts as a fault of the gimbal.
    """

    gimbal: Gimbal
    clock: Clock
    limits: Limits
    fault_limits: FaultLimits


@dataclass(frozen=True, slots=True, kw_only=True)
class Situation:
    """All that decides what the gimbal is told next.

    Attributes:
        mode: The present one, after all faults and orders of this step.
        target: The gimbal angle where the movement of the mode ends, or nothing if it has none.
        may_search: Whether the mode searches for an unknown position, there is time left for that,
            and no fault of the gimbal is listed.
        search: Which way a search has to turn now, `FIND_REFERENCE` or `SEARCH_LOOK_BACK_ANGLE`.
        has_answer: Whether the gimbal has answered in this step.
        angle: Where it is, or nothing if it has no reference yet.
        running: The last order that it took since the mode began.
        has_failed: Whether the step before this one failed.
        has_arrived: Whether the movement has ended at its target since the mode began.
    """

    mode: Mode
    target: Radians | None
    may_search: bool
    search: Order
    has_answer: bool
    angle: Radians | None
    running: Move | Order
    has_failed: bool
    has_arrived: bool


def decide(situation: Situation, limits: Limits) -> Move | Order:
    """Choose the one order for this step. This is where a wrong movement would begin.

    Args:
        situation: As just measured.
        limits: Those of the gimbal.

    Returns:
        `STOP` wherever nothing has to turn, at every step again; while observing too, until
        `motion` can follow requests. A search is ordered once and then `NOTHING`, because a second
        order would begin it again; once it has to turn the other way, that is ordered once too. A
        movement is a `Move` from `limit_move`. If one answer is lost, a movement goes on, and at
        the second it stops. A search goes on, because it ends by itself.
    """
    if situation.mode in RESTING or situation.has_arrived:
        return Order.STOP
    is_searching = situation.may_search and situation.running in SEARCHES
    if not situation.has_answer:
        is_moving = isinstance(situation.running, Move) and not situation.has_failed
        return Order.NOTHING if is_searching or is_moving else Order.STOP
    if situation.angle is None:
        wanted = situation.search if situation.may_search else Order.STOP
        is_ordered = is_searching and situation.running is situation.search
        return Order.NOTHING if is_ordered else wanted
    if situation.target is None:
        return Order.STOP
    if situation.mode is Mode.STOW:
        return plan_stow(situation.angle, limits) or Order.STOP
    wanted = Move(gimbal_angle=situation.target, rate=MAX_GIMBAL_DIAGNOSIS_RATE)
    return limit_move(wanted, situation.angle, MAX_GIMBAL_DIAGNOSIS_RATE, limits) or Order.STOP


def carry_out(gimbal: Gimbal, order: Move | Order) -> None:
    """Tell the gimbal what was decided. Nothing else in `motion` may move it.

    Args:
        gimbal: Real or simulated.
        order: From `decide`.

    Raises:
        DeviceError: If the gimbal does not take the order.
    """
    match order:
        case Move():
            gimbal.move(order.gimbal_angle, order.rate)
        case Order.STOP:
            gimbal.stop()
        case Order.FIND_REFERENCE:
            gimbal.find_reference(MAX_GIMBAL_SEARCH_RATE * -1)
        case Order.LOOK_BACK:
            gimbal.find_reference(MAX_GIMBAL_SEARCH_RATE)
        case Order.NOTHING:
            pass


def _lists_motor(state: ModeState) -> bool:
    """Tell whether the list says that the motor is off."""
    return any(fault.kind is GimbalFault.MOTOR_OFF for fault in state.faults)


class MotionLoop:
    """Holds the gimbal, the mode and the deadman timer between steps."""

    def __init__(self, devices: MotionDevices, start: str) -> None:
        """Start in safe mode, without touching the gimbal.

        Args:
            devices: Real or simulated.
            start: A random identifier that no earlier start had (SAF-013).
        """
        uptime = devices.clock.uptime()
        self._gimbal = devices.gimbal
        self._clock = devices.clock
        self._limits = devices.limits
        self._fault_limits = devices.fault_limits
        self._state = first_state(start, uptime)
        self._task = new_task(must_clear=False, settings_digest=None)
        self._watch = first_watch(uptime)
        self._last_contact = uptime
        self._last_step = uptime
        self._ready: ObserverReady | None = None
        self._lasting: frozenset[FaultKind] = frozenset()
        self._last_angle: Radians | None = None

    def step(self, received: Sequence[MotionInput]) -> list[MotionMessage]:
        """Do everything once: read, note faults, handle orders, and give the gimbal one order.

        A gimbal that fails never raises an error here. One lost answer is a disturbance in the
        report; a gimbal that stays silent becomes a fault, as does all else that `GimbalFault` and
        `Danger` name. Faults come before orders, so an order whose sender cannot have known the
        newest fault is refused. While observing, the gimbal only stops for now: following a
        `PointingRequest` is not written yet.

        Args:
            received: The messages since the last step, oldest first.

        Returns:
            One reply for each `ModeRequest`, and then the report for the observer and the courier.

        Raises:
            ValueError: If the clock runs backwards or gives no finite time, after telling the
                gimbal to stop. No time limit could be trusted any more, so `motion` has to start
                anew, which begins in safe mode.
        """
        uptime = self._clock.uptime()
        if not float(self._last_step) <= float(uptime) < math.inf:
            self._try(Order.STOP)
            raise ValueError(f"the clock went from {self._last_step} to {uptime}")
        self._last_step = uptime
        reading, trouble = self._read()
        self._hear(received, uptime)
        self._note_faults(reading, uptime)
        self._note_other_settings(received, uptime)
        for message in received:
            if isinstance(message, FaultNotice):
                self._become(hear_notice(self._state, message, uptime), uptime)
        if is_over(self._state, self._task, self._watch.angle, uptime, self._limits):
            self._become(end_task(self._state, uptime), uptime)
        replies = self._handle_orders(received, uptime)
        self._command(reading, trouble, uptime)
        return [*replies, self._report(uptime)]

    def _read(self) -> tuple[Reading | None, str]:
        """Ask the gimbal for everything once.

        Defaults:
            Nothing, and a sentence that says why, if it does not answer.
        """
        try:
            return read(self._gimbal), ""
        except DeviceError as error:
            return None, f"the gimbal does not answer: {error}"

    def _become(self, state: ModeState, uptime: Seconds) -> None:
        """Take over a state. If a mode has begun, nothing of the task before it counts.

        The motor may run again only if an order has taken its fault off the list.
        """
        before = self._state
        self._state = state
        begins = (state.mode, state.mode_order, state.mode_since)
        if begins == (before.mode, before.mode_order, before.mode_since):
            return
        ready = self._fresh_ready(uptime)
        self._task = new_task(
            must_clear=_lists_motor(before) and not _lists_motor(state),
            settings_digest=None if ready is None else ready.settings_digest,
        )
        is_ordered = state.mode not in {Mode.SAFE, Mode.STANDBY}
        self._watch = (
            forgive(self._watch) if is_ordered else replace(self._watch, running=Order.NOTHING)
        )

    def _hear(self, received: Sequence[MotionInput], uptime: Seconds) -> None:
        """Remember contacts, signs of life, finished parts of the present task and the old angle.

        A contact in the future counts as one now, and one without a finite time not at all.
        """
        for message in received:
            match message:
                case GroundContact() if math.isfinite(message.received_at_uptime):
                    came_at = min(message.received_at_uptime, uptime)
                    self._last_contact = max(self._last_contact, came_at)
                case ObserverReady():
                    self._ready = message
                case TaskFinished(start=self._state.start, mode_order=self._state.mode_order):
                    finished = self._task.finished | {message.process}
                    self._task = replace(self._task, finished=finished)
                case LastAngle() if math.isfinite(message.gimbal_angle):
                    if self._last_angle is None:
                        self._last_angle = message.gimbal_angle
                case _:
                    pass

    def _note_faults(self, reading: Reading | None, uptime: Seconds) -> None:
        """Put on the list what `motion` itself notices in this step."""
        before = self._watch
        if reading is not None:
            self._watch = take_reading(before, reading, uptime, self._limits)
            self._last_angle = self._last_angle if reading.angle is None else reading.angle
            target = target_of(self._state, self._limits)
            self._task = note_angles(self._task, target, before.angle, reading.angle, self._limits)
        lasting = dict(self._lasting_faults(reading, uptime))
        listed = {fault.kind for fault in self._state.faults}
        found = [
            (kind, text)
            for kind, text in lasting.items()
            if kind not in self._lasting or kind not in listed
        ]
        unknown = {GimbalFault.MOTOR_OFF} if reading is None else set[FaultKind]()
        self._lasting = frozenset(lasting) | (self._lasting & unknown)
        if before.angle is not None and self._watch.angle is None:
            found.append((GimbalFault.POSITION_LOST, "the gimbal has forgotten its position"))
        if has_drifted(self._watch, self._fault_limits):
            found.append((Danger.UNORDERED_MOVEMENT, "the gimbal moved although nobody ordered it"))
            self._watch = rest_anew(self._watch, uptime)
        found.extend(overdue(self._state, self._task, self._watch.angle, uptime, self._limits))
        for kind, text in found:
            self._become(note_fault(self._state, kind, text, uptime), uptime)

    def _note_other_settings(self, received: Sequence[MotionInput], uptime: Seconds) -> None:
        """Notice if the observer has used other settings since observing began, even briefly."""
        digest = self._task.settings_digest
        has_changed = any(
            message.settings_digest != digest and uptime < message.expires_at_uptime
            for message in received
            if isinstance(message, ObserverReady)
        )
        if has_changed and self._state.mode is Mode.OBSERVING:
            text = "the observer changed its settings while observing"
            self._become(note_fault(self._state, OtherFault.SETTINGS, text, uptime), uptime)

    def _lasting_faults(
        self, reading: Reading | None, uptime: Seconds
    ) -> Iterator[tuple[FaultKind, str]]:
        """Find the faults that hold right now. They are noted when they begin, not at each step."""
        if contact_time_left(self._last_contact, uptime) <= Seconds(0.0):
            yield Danger.NO_CONTACT, "no message from the ground for three weeks"
        if self._watch.failed_for >= self._fault_limits.longest_silence:
            yield GimbalFault.GIMBAL_SILENT, self._watch.trouble
        if reading is not None and reading.motor_fault is not None and not self._task.must_clear:
            yield GimbalFault.MOTOR_OFF, reading.motor_fault

    def _fresh_ready(self, uptime: Seconds) -> ObserverReady | None:
        """Give the observer's last sign of life, or nothing if it has expired."""
        ready = self._ready
        return ready if ready is not None and uptime < ready.expires_at_uptime else None

    def _handle_orders(
        self, received: Sequence[MotionInput], uptime: Seconds
    ) -> tuple[CommandReply, ...]:
        """Carry out or refuse every order. One that is carried out is a contact as well."""
        ready = self._fresh_ready(uptime)
        readiness = Readiness(
            knows_position=self._watch.angle is not None,
            settings_digest=None if ready is None else ready.settings_digest,
            limits=self._limits,
        )
        requests = tuple(message for message in received if isinstance(message, ModeRequest))
        state, replies = handle_orders(self._state, requests, readiness, uptime)
        self._become(state, uptime)
        if any(reply.outcome is Outcome.DONE for reply in replies):
            self._last_contact = uptime
        return replies

    def _clear_motor(self, reading: Reading | None) -> str:
        """Let the motor run again, if an order wants that and the gimbal has just answered.

        Without an answer, there could be a newer fault that the ground does not know.

        Defaults:
            A sentence that says what went wrong, instead of an error; empty if nothing did.
        """
        if reading is None or not self._task.must_clear:
            return ""
        try:
            if reading.motor_fault is not None:
                self._gimbal.stop()
                self._gimbal.clear_fault()
        except DeviceError as error:
            return f"the gimbal does not forget its fault: {error}"
        self._task = replace(self._task, must_clear=False)
        return ""

    def _command(self, reading: Reading | None, trouble: str, uptime: Seconds) -> None:
        """Give the gimbal its order for this step, and remember whether that worked."""
        situation = Situation(
            mode=self._state.mode,
            target=target_of(self._state, self._limits),
            may_search=may_search(self._state, self._task, uptime, self._limits),
            search=which_search(self._task, self._last_angle, uptime),
            has_answer=reading is not None,
            angle=self._watch.angle,
            running=self._watch.running,
            has_failed=self._watch.failed_since is not None,
            has_arrived=self._task.has_arrived,
        )
        refusal = self._clear_motor(reading)
        order = Order.STOP if refusal else decide(situation, self._limits)
        if order in SEARCHES and self._task.search_since is None:
            self._task = replace(self._task, search_since=uptime)
        trouble = self._try(order) or refusal or trouble
        if trouble == "":
            self._watch = note_success(self._watch, order, uptime)
            return
        if situation.has_failed and order not in {Order.NOTHING, Order.STOP}:
            self._try(Order.STOP)
        self._watch = note_failure(self._watch, order, trouble, uptime)

    def _try(self, order: Move | Order) -> str:
        """Tell the gimbal something.

        Defaults:
            A sentence that says what went wrong, instead of an error; empty if nothing did.
        """
        try:
            carry_out(self._gimbal, order)
        except DeviceError as error:
            return f"the gimbal does not take orders: {error}"
        return ""

    def _problems(self, uptime: Seconds) -> Iterator[Problem]:
        """List the disturbances of this moment."""
        if self._watch.failed_since is not None:
            yield Problem(
                process=Process.MOTION,
                noticed_at=self._watch.failed_since,
                text=self._watch.trouble,
            )
        ready = self._ready
        is_silent = ready is not None and self._fresh_ready(uptime) is None
        if ready is not None and is_silent and self._state.mode is Mode.OBSERVING:
            yield Problem(
                process=Process.MOTION,
                noticed_at=ready.expires_at_uptime,
                text="the observer is silent while observing",
            )

    def _report(self, uptime: Seconds) -> MotionReport:
        """Sum up the state after this step."""
        state, watch = self._state, self._watch
        is_known = watch.rest_angle is not None and watch.measured_at == uptime
        rests_at = watch.angle if is_known else None
        return MotionReport(
            start=state.start,
            reported_at_uptime=uptime,
            measured_at_uptime=watch.measured_at,
            mode=state.mode,
            mode_order=state.mode_order,
            step=state.step,
            gimbal_angle=watch.angle,
            rate=watch.rate,
            is_stowed=rests_at is not None and is_at_stow(rests_at, self._limits),
            is_initialized=state.is_initialized,
            settings_digest=None,
            contact_time_left=contact_time_left(self._last_contact, uptime),
            last_order=state.last_order,
            last_fault=state.last_fault,
            faults=state.faults,
            problems=tuple(self._problems(uptime)),
        )
