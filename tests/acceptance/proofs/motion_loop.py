"""The gimbal gets only orders that its mode allows, and a stop comes before everything else.

`decide` chooses the order and `carry_out` passes it on. The claims about whole steps of the loop
use a stand-in that records what the gimbal is told. All limits are invented.
"""

import math
from itertools import product
from typing import override

from pact.common.contracts.commands import (
    Diagnose,
    EnterSafeMode,
    EnterStandby,
    FindReference,
    Initialize,
    Knowledge,
    ModeCommand,
    Observe,
    SlowMove,
    Stow,
    TakeRawImages,
)
from pact.common.contracts.devices import Clock, DeviceError, Gimbal
from pact.common.contracts.health import Danger, GimbalFault, Mode, OtherFault, Process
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
from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds
from pact.flight.motion.limits import Limits, Move, limit_move
from pact.flight.motion.loop import (
    MotionDevices,
    MotionInput,
    MotionLoop,
    Situation,
    carry_out,
    decide,
)
from pact.flight.motion.watch import SEARCHES, FaultLimits, Order

START = "this start"
DIGEST = "a digest"
BOTH = (False, True)
LOWEST, MIDDLE, HIGHEST = (Radians(math.radians(degrees)) for degrees in (2, 45, 90))
LIMITS = Limits(
    lowest=LOWEST,
    highest=HIGHEST,
    tolerance=Radians(0.001),
    braking_time=Seconds(0.25),
    longest_search=Seconds(100.0),
)
FAULT_LIMITS = FaultLimits(longest_silence=Seconds(1.0), largest_drift=Radians(0.01))
STOW_RATE, SLOW_RATE = (RadiansPerSecond(math.radians(degrees)) for degrees in (2, 1))
SOME_MOVE = Move(off_nadir_angle=MIDDLE, rate=SLOW_RATE)
TURNING = {Mode.STOW, Mode.INITIALIZATION, Mode.DIAGNOSIS}
ANGLES = (None, Radians(-0.1), LOWEST, Radians(0.5), MIDDLE, HIGHEST, Radians(1.7))
ORDERS: tuple[Move | Order, ...] = (SOME_MOVE, *Order)


class SilentClock(Clock):
    """A clock that a proof sets by hand."""

    now = Seconds(1000.0)

    @override
    def utc(self) -> Seconds:
        return self.now

    @override
    def uptime(self) -> Seconds:
        return self.now


class RecordingGimbal(Gimbal):
    """Remembers every order, even one that it refuses. It stays where it is.

    `Order.NOTHING` stands for the order to forget a fault of the motor.
    """

    def __init__(self, angle: Radians | None) -> None:
        self.where = angle
        self.motor: str | None = None
        self.answers = True
        self.refuses = False
        self.orders: list[Move | Order] = []
        self.search_rates: list[RadiansPerSecond] = []

    @override
    def angle(self) -> Radians | None:
        if not self.answers:
            raise DeviceError("no answer")
        return self.where

    @override
    def find_reference(self, rate: RadiansPerSecond) -> None:
        self.search_rates.append(rate)
        self._take(Order.FIND_REFERENCE if rate > SLOW_RATE * 0 else Order.LOOK_BACK)

    @override
    def move(self, off_nadir_angle: Radians, rate: RadiansPerSecond) -> None:
        self._take(Move(off_nadir_angle=off_nadir_angle, rate=rate))

    @override
    def stop(self) -> None:
        self._take(Order.STOP)

    @override
    def fault(self) -> str | None:
        return self.motor

    @override
    def clear_fault(self) -> None:
        self._take(Order.NOTHING)
        self.motor = None

    def _take(self, order: Move | Order) -> None:
        self.orders.append(order)
        if self.refuses:
            raise DeviceError("refused")


def situations(mode: Mode) -> list[Situation]:
    return [
        Situation(
            mode=mode,
            target=target,
            may_search=may_search,
            search=search,
            has_answer=has_answer,
            angle=angle,
            running=running,
            has_failed=has_failed,
            has_arrived=has_arrived,
        )
        for target in (None, MIDDLE, HIGHEST)
        for angle in ANGLES
        for running in ORDERS
        for search in (Order.FIND_REFERENCE, Order.LOOK_BACK)
        for may_search, has_answer, has_failed, has_arrived in product(BOTH, repeat=4)
    ]


def devices_with(gimbal: Gimbal, clock: Clock) -> MotionDevices:
    return MotionDevices(gimbal=gimbal, clock=clock, limits=LIMITS, fault_limits=FAULT_LIMITS)


def commands(known: Knowledge) -> tuple[ModeCommand, ...]:
    return (
        EnterSafeMode(),
        EnterStandby(known=known),
        Observe(known=known, settings_digest=DIGEST),
        Diagnose(known=known, step=SlowMove(off_nadir_angle=MIDDLE)),
        Diagnose(known=known, step=FindReference()),
        Diagnose(known=known, step=TakeRawImages(count=1)),
        Stow(known=Knowledge(start="another start", fault_number=0)),
        Initialize(known=Knowledge(start=START, fault_number=1)),
    )


def prove_the_gimbal_is_told_to_stop_where_it_may_not_turn(mode: Mode) -> None:
    for situation in situations(mode):
        if mode not in TURNING or situation.has_arrived:
            assert decide(situation, LIMITS) is Order.STOP


def prove_a_search_needs_an_unknown_position_and_time(mode: Mode) -> None:
    for situation in situations(mode):
        order = decide(situation, LIMITS)
        is_unknown = situation.has_answer and situation.angle is None
        is_free = mode in TURNING and situation.may_search and not situation.has_arrived
        wants_one = is_unknown and is_free and situation.running is not situation.search
        assert (order in SEARCHES) == wants_one
        assert order not in SEARCHES or order is situation.search


def prove_every_movement_is_limited_and_heads_for_the_target(mode: Mode) -> None:
    rate = STOW_RATE if mode is Mode.STOW else SLOW_RATE
    for situation in situations(mode):
        order = decide(situation, LIMITS)
        target, angle = situation.target, situation.angle
        if mode is Mode.STOW:
            target = None if target is None else HIGHEST
        may_move = mode in TURNING and situation.has_answer and not situation.has_arrived
        if target is None or angle is None or not may_move:
            assert not isinstance(order, Move)
        else:
            assert order == limit_move(Move(off_nadir_angle=target, rate=rate), angle, rate, LIMITS)


def prove_the_gimbal_is_left_alone_only_during_a_search_or_after_one_lost_answer(
    mode: Mode,
) -> None:
    for situation in situations(mode):
        if decide(situation, LIMITS) is Order.NOTHING:
            assert mode in TURNING
            assert not situation.has_arrived
            is_lost = situation.angle is None or not situation.has_answer
            is_ordered = situation.running in SEARCHES and situation.may_search
            is_searching = is_lost and is_ordered
            is_moving = isinstance(situation.running, Move)
            is_first_loss = not situation.has_answer and not situation.has_failed
            assert is_searching or (is_moving and is_first_loss)


def prove_a_lost_answer_does_not_stop_a_turning_gimbal(mode: Mode) -> None:
    for situation in situations(mode):
        is_searching = situation.running in SEARCHES and situation.may_search
        if mode in TURNING and not situation.has_arrived and not situation.has_answer:
            assert not is_searching or decide(situation, LIMITS) is Order.NOTHING
        is_first_loss = not situation.has_answer and not situation.has_failed
        is_turning = mode in TURNING and not situation.has_arrived
        if is_first_loss and is_turning and isinstance(situation.running, Move):
            assert decide(situation, LIMITS) is Order.NOTHING


def prove_the_gimbal_is_told_exactly_what_was_decided(
    angle: Radians, rate: RadiansPerSecond
) -> None:
    if not math.isfinite(angle) or not math.isfinite(rate):
        return
    for order in (Move(off_nadir_angle=angle, rate=rate), *Order):
        gimbal = RecordingGimbal(MIDDLE)
        carry_out(gimbal, order)
        assert gimbal.orders == ([] if order is Order.NOTHING else [order])
        rates = {Order.FIND_REFERENCE: [SLOW_RATE], Order.LOOK_BACK: [SLOW_RATE * -1]}
        assert gimbal.search_rates == (rates.get(order, []) if isinstance(order, Order) else [])


def prove_the_first_step_only_stops() -> None:
    known = Knowledge(start=START, fault_number=0)
    clock = SilentClock()
    others: tuple[MotionInput, ...] = (
        GroundContact(received_at_uptime=clock.now),
        ObserverReady(settings_digest=DIGEST, expires_at_uptime=Seconds(2000.0)),
        TaskFinished(process=Process.OBSERVER, start=START, mode_order=1),
        FaultNotice(kind=OtherFault.CAMERA, text="no image", noticed_at=clock.now),
        PointingRequest(
            off_nadir_angle=MIDDLE,
            rate=SLOW_RATE,
            valid_at_uptime=clock.now,
            expires_at_uptime=Seconds(2000.0),
        ),
        LastAngle(off_nadir_angle=HIGHEST),
    )
    orders = tuple(ModeRequest(number=5, command=command) for command in commands(known))
    for angle in ANGLES:
        for message in (*others, *orders):
            gimbal = RecordingGimbal(angle)
            MotionLoop(devices_with(gimbal, clock), START).step([message])
            assert gimbal.orders == [Order.STOP]
            assert gimbal.search_rates == []


class Trial:
    """A loop after its first step, with its gimbal and its clock at hand."""

    def __init__(self, angle: Radians | None, motor: str | None = None) -> None:
        self.gimbal, self.clock = RecordingGimbal(angle), SilentClock()
        self.gimbal.motor = motor
        self.loop = MotionLoop(devices_with(self.gimbal, self.clock), START)
        self.report = self.step()

    def step(self, *messages: MotionInput, after: float = 0.05) -> MotionReport:
        self.gimbal.orders.clear()
        self.clock.now += Seconds(after)
        *_, report = self.loop.step(messages)
        assert isinstance(report, MotionReport)
        self.report = report
        return report

    def begin(self, mode: Mode) -> None:
        known = Knowledge(start=START, fault_number=self.report.last_fault)
        command = Stow(known=known) if mode is Mode.STOW else Initialize(known=known)
        assert self.step(ModeRequest(number=5, command=command)).mode is mode


def prove_a_stow_needs_only_one_valid_order() -> None:
    for angle, motor in product(ANGLES, (None, "overload")):
        trial = Trial(angle, motor)
        trial.begin(Mode.STOW)
        *before, order = trial.gimbal.orders
        assert before == ([] if motor is None else [Order.STOP, Order.NOTHING])
        if angle is None:
            assert order is Order.LOOK_BACK
        else:
            wanted = Move(off_nadir_angle=HIGHEST, rate=STOW_RATE)
            assert order == limit_move(wanted, angle, STOW_RATE, LIMITS)


def prove_a_motor_fault_that_the_ground_cannot_know_is_not_cleared() -> None:
    for mode, angle in product((Mode.STOW, Mode.INITIALIZATION), (None, MIDDLE)):
        trial = Trial(angle)
        trial.gimbal.motor, trial.gimbal.answers = "overload", False
        trial.begin(mode)
        assert trial.gimbal.orders == [Order.STOP]
        trial.gimbal.answers = True
        (fault,) = trial.step().faults
        assert fault.kind is GimbalFault.MOTOR_OFF
        assert trial.gimbal.orders == [Order.STOP]


def prove_nothing_turns_before_the_motor_fault_is_cleared() -> None:
    for angle, answers in product((None, MIDDLE), BOTH):
        trial = Trial(angle, "overload")
        trial.gimbal.answers, trial.gimbal.refuses = answers, answers
        trial.begin(Mode.STOW)
        assert set(trial.gimbal.orders) == {Order.STOP}
        trial.gimbal.answers, trial.gimbal.refuses = True, False
        trial.step()
        stop, clear, order = trial.gimbal.orders
        assert (stop, clear) == (Order.STOP, Order.NOTHING)
        assert order not in {Order.STOP, Order.NOTHING}


def prove_a_movement_that_nobody_ordered_is_a_danger() -> None:
    for mode, refuses in product((Mode.STANDBY, Mode.STOW), BOTH):
        trial = Trial(HIGHEST)
        known = Knowledge(start=START, fault_number=0)
        command = Stow(known=known) if mode is Mode.STOW else EnterStandby(known=known)
        trial.step(ModeRequest(number=5, command=command))
        trial.gimbal.refuses = refuses
        for _ in range(10):
            assert trial.step().mode is mode
        trial.gimbal.where = MIDDLE
        report = trial.step()
        assert [fault.kind for fault in report.faults] == [Danger.UNORDERED_MOVEMENT]
        assert report.mode is Mode.SAFE
        assert trial.gimbal.orders == [Order.STOP]


def prove_an_initialization_never_moves_a_gimbal_that_knows_its_position() -> None:
    trial = Trial(MIDDLE)
    trial.begin(Mode.INITIALIZATION)
    for _ in range(130):
        assert trial.gimbal.orders == [Order.STOP]
        trial.step(after=1.0)
    assert trial.report.mode is Mode.SAFE


def prove_a_search_is_ordered_once_and_stopped_when_its_time_is_up() -> None:
    for mode, answers in product((Mode.STOW, Mode.INITIALIZATION), BOTH):
        trial = Trial(None)
        trial.step(LastAngle(off_nadir_angle=MIDDLE))
        trial.begin(mode)
        assert trial.gimbal.orders == [Order.FIND_REFERENCE]
        trial.gimbal.answers = answers
        trial.step()
        trial.gimbal.answers = True
        assert trial.gimbal.orders == []
        for _ in range(98):
            trial.step(after=1.0)
            assert trial.gimbal.orders == []
        for _ in range(5):
            trial.step(after=2.0)
            assert trial.gimbal.orders == [Order.STOP]
            assert trial.report.faults[0].kind is GimbalFault.REFERENCE_NOT_FOUND


def prove_a_search_turns_back_once_if_the_mark_may_lie_behind() -> None:
    angles = (None, Radians(math.nan), HIGHEST, Radians(math.radians(87)))
    for mode, angle in product((Mode.STOW, Mode.INITIALIZATION), angles):
        trial = Trial(None)
        if angle is not None:
            trial.step(LastAngle(off_nadir_angle=angle))
        trial.begin(mode)
        orders = list(trial.gimbal.orders)
        for _ in range(96):
            trial.step(after=1.0)
            orders += trial.gimbal.orders
            assert len(trial.gimbal.orders) <= 1
        assert orders == [Order.LOOK_BACK, Order.FIND_REFERENCE]


def prove_an_old_angle_is_no_position_and_starts_nothing() -> None:
    for angle in (LOWEST, MIDDLE, HIGHEST):
        trial = Trial(None)
        report = trial.step(LastAngle(off_nadir_angle=angle))
        assert (report.off_nadir_angle, report.is_stowed) == (None, False)
        assert trial.gimbal.orders == [Order.STOP]


def prove_another_order_begins_a_search_again() -> None:
    trial = Trial(None)
    trial.begin(Mode.STOW)
    trial.step()
    assert trial.gimbal.orders == []
    known = Knowledge(start=START, fault_number=0)
    trial.step(ModeRequest(number=6, command=Stow(known=known)))
    assert trial.gimbal.orders == [Order.LOOK_BACK]


def prove_a_gimbal_that_refuses_to_move_is_told_to_stop() -> None:
    trial = Trial(MIDDLE)
    trial.gimbal.refuses = True
    trial.begin(Mode.STOW)
    for _ in range(5):
        trial.step()
        assert trial.gimbal.orders[-1] is Order.STOP


def prove_the_order_for_safe_mode_stops_even_a_silent_gimbal_at_every_step() -> None:
    modes = (Mode.STOW, Mode.INITIALIZATION)
    for mode, angle, answers, refuses in product(modes, (None, MIDDLE), BOTH, BOTH):
        trial = Trial(angle)
        trial.begin(mode)
        trial.gimbal.answers, trial.gimbal.refuses = answers, refuses
        trial.step(ModeRequest(number=1, command=EnterSafeMode()))
        for _ in range(30):
            assert trial.gimbal.orders == [Order.STOP]
            assert trial.report.mode is Mode.SAFE
            trial.step()
