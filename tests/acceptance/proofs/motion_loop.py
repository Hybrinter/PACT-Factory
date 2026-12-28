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
from pact.common.contracts.health import Mode, OtherFault, Process
from pact.common.contracts.messages import (
    FaultNotice,
    GroundContact,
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
from pact.flight.motion.watch import FaultLimits, Order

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
    """Remembers every order that could move or stop it. It stays where it is."""

    def __init__(self, angle: Radians | None) -> None:
        self.where = angle
        self.answers = True
        self.orders: list[Move | Order] = []
        self.search_rates: list[RadiansPerSecond] = []

    @override
    def angle(self) -> Radians | None:
        if not self.answers:
            raise DeviceError("no answer")
        return self.where

    @override
    def find_reference(self, rate: RadiansPerSecond) -> None:
        self.orders.append(Order.FIND_REFERENCE)
        self.search_rates.append(rate)

    @override
    def move(self, off_nadir_angle: Radians, rate: RadiansPerSecond) -> None:
        self.orders.append(Move(off_nadir_angle=off_nadir_angle, rate=rate))

    @override
    def stop(self) -> None:
        self.orders.append(Order.STOP)

    @override
    def fault(self) -> str | None:
        return None

    @override
    def clear_fault(self) -> None:
        self.orders.append(Order.NOTHING)


def situations(mode: Mode) -> list[Situation]:
    return [
        Situation(
            mode=mode,
            target=target,
            may_search=may_search,
            has_answer=has_answer,
            angle=angle,
            running=running,
            has_failed=has_failed,
            has_arrived=has_arrived,
        )
        for target in (None, MIDDLE, HIGHEST)
        for angle in ANGLES
        for running in ORDERS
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
        is_running = situation.running is Order.FIND_REFERENCE
        wants_one = is_unknown and is_free and not is_running
        assert (order is Order.FIND_REFERENCE) == wants_one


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
            is_searching = situation.running is Order.FIND_REFERENCE and situation.may_search
            is_moving = isinstance(situation.running, Move)
            is_first_loss = not situation.has_answer and not situation.has_failed
            assert is_searching or (is_moving and is_first_loss)


def prove_a_lost_answer_does_not_stop_a_turning_gimbal(mode: Mode) -> None:
    for situation in situations(mode):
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
        is_search = order is Order.FIND_REFERENCE
        assert gimbal.search_rates == ([SLOW_RATE] if is_search else [])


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
    )
    orders = tuple(ModeRequest(number=5, command=command) for command in commands(known))
    for angle in ANGLES:
        for message in (*others, *orders):
            gimbal = RecordingGimbal(angle)
            MotionLoop(devices_with(gimbal, clock), START).step([message])
            assert gimbal.orders == [Order.STOP]
            assert gimbal.search_rates == []


def prove_a_stow_needs_only_one_valid_order() -> None:
    known = Knowledge(start=START, fault_number=0)
    for angle in ANGLES:
        gimbal = RecordingGimbal(angle)
        loop = MotionLoop(devices_with(gimbal, SilentClock()), START)
        loop.step([ModeRequest(number=5, command=Stow(known=known))])
        assert gimbal.orders[:2] == [Order.STOP, Order.NOTHING]
        (order,) = gimbal.orders[2:]
        if angle is None:
            assert order is Order.FIND_REFERENCE
        else:
            wanted = Move(off_nadir_angle=HIGHEST, rate=STOW_RATE)
            assert order == limit_move(wanted, angle, STOW_RATE, LIMITS)


def prove_the_order_for_safe_mode_stops_even_a_silent_gimbal() -> None:
    known = Knowledge(start=START, fault_number=0)
    turning: tuple[ModeCommand, ...] = (Stow(known=known), Initialize(known=known))
    for command, angle, answers in product(turning, (None, MIDDLE), BOTH):
        gimbal, clock = RecordingGimbal(angle), SilentClock()
        loop = MotionLoop(devices_with(gimbal, clock), START)
        loop.step([ModeRequest(number=5, command=command)])
        gimbal.answers = answers
        gimbal.orders.clear()
        clock.now = Seconds(1000.05)
        *_, report = loop.step([ModeRequest(number=1, command=EnterSafeMode())])
        assert gimbal.orders == [Order.STOP]
        assert isinstance(report, MotionReport)
        assert report.mode is Mode.SAFE
