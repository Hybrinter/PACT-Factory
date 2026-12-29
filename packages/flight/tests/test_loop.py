"""Tests of the single order of each step, and of a gimbal that loses orders. Limits are invented.

Whole stows and searches are tested against the simulated gimbal, in `packages/bench/tests`.
"""

import math
from dataclasses import replace
from typing import override

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.common.contracts.commands import EnterSafeMode, Knowledge, Stow
from pact.common.contracts.devices import Clock, DeviceError, Gimbal
from pact.common.contracts.health import Danger, GimbalFault, Mode
from pact.common.contracts.messages import ModeRequest, MotionReport
from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds
from pact.flight.motion.limits import Limits, Move, limit_move
from pact.flight.motion.loop import MotionDevices, MotionLoop, Situation, carry_out, decide
from pact.flight.motion.stow import plan_stow
from pact.flight.motion.watch import FaultLimits, Order

LIMITS = Limits(
    lowest=Radians(math.radians(2)),
    highest=Radians(math.radians(90)),
    tolerance=Radians(math.radians(0.1)),
    braking_time=Seconds(0.25),
    longest_search=Seconds(100.0),
)
FAULT_LIMITS = FaultLimits(longest_silence=Seconds(1.0), largest_drift=Radians(0.01))
SLOW = RadiansPerSecond(math.radians(1))
MOVE = Move(off_nadir_angle=Radians(1.0), rate=SLOW)
STOWING = Situation(
    mode=Mode.STOW,
    target=LIMITS.highest,
    may_search=True,
    search=Order.FIND_REFERENCE,
    has_answer=True,
    angle=Radians(0.5),
    running=MOVE,
    has_failed=False,
    has_arrived=False,
)
RESTING = (Mode.SAFE, Mode.STANDBY, Mode.OBSERVING)

angles = st.floats(0, 1.6).map(Radians)
orders = st.sampled_from([MOVE, *Order])


class Listener(Gimbal):
    """Writes down what it is told, and refuses what is in `refused`."""

    def __init__(self) -> None:
        self.where: Radians | None = Radians(0.5)
        self.motor: str | None = None
        self.told: list[str] = []
        self.refused: set[str] = set()
        self.moves: list[Move] = []
        self.search_rates: list[RadiansPerSecond] = []

    def _hear(self, word: str) -> None:
        self.told.append(word)
        if word in self.refused:
            raise DeviceError(f"{word} was lost")

    @override
    def angle(self) -> Radians | None:
        return self.where

    @override
    def fault(self) -> str | None:
        return self.motor

    @override
    def move(self, off_nadir_angle: Radians, rate: RadiansPerSecond) -> None:
        self.moves.append(Move(off_nadir_angle=off_nadir_angle, rate=rate))
        self._hear("move")

    @override
    def stop(self) -> None:
        self._hear("stop")

    @override
    def find_reference(self, rate: RadiansPerSecond) -> None:
        self.search_rates.append(rate)
        self._hear("search")

    @override
    def clear_fault(self) -> None:
        self._hear("clear")
        self.motor = None


class Hand(Clock):
    """A clock that a test moves by hand."""

    now = Seconds(10.0)

    @override
    def utc(self) -> Seconds:
        return self.now

    @override
    def uptime(self) -> Seconds:
        return self.now


@given(angles, orders, st.sampled_from(RESTING))
def test_the_gimbal_is_told_to_stop_wherever_it_has_to_rest(
    angle: Radians, running: Move | Order, mode: Mode
) -> None:
    resting = replace(STOWING, mode=mode, angle=angle, running=running)
    assert decide(resting, LIMITS) is Order.STOP
    assert decide(replace(resting, has_answer=False), LIMITS) is Order.STOP
    arrived = replace(STOWING, angle=angle, running=running, has_arrived=True)
    assert decide(arrived, LIMITS) is Order.STOP


@given(angles, angles)
def test_a_movement_is_limited(angle: Radians, target: Radians) -> None:
    assert decide(replace(STOWING, angle=angle), LIMITS) == plan_stow(angle, LIMITS)
    diagnosis = replace(STOWING, mode=Mode.DIAGNOSIS, angle=angle, target=target)
    wanted = Move(off_nadir_angle=target, rate=SLOW)
    assert decide(diagnosis, LIMITS) == limit_move(wanted, angle, SLOW, LIMITS)
    assert decide(replace(diagnosis, target=None), LIMITS) is Order.STOP


@given(angles)
def test_only_the_first_lost_answer_leaves_a_movement_alone(angle: Radians) -> None:
    lost = replace(STOWING, has_answer=False, angle=angle, may_search=False)
    assert decide(lost, LIMITS) is Order.NOTHING
    assert decide(replace(lost, has_failed=True), LIMITS) is Order.STOP
    for order in Order:
        assert decide(replace(lost, running=order), LIMITS) is Order.STOP


def test_a_search_is_ordered_once_and_ends_when_its_time_is_up() -> None:
    unknown = replace(STOWING, angle=None, running=Order.STOP)
    assert decide(unknown, LIMITS) is Order.FIND_REFERENCE
    searching = replace(unknown, running=Order.FIND_REFERENCE)
    for has_answer in (True, False):
        for has_failed in (True, False):
            now = replace(searching, has_answer=has_answer, has_failed=has_failed)
            assert decide(now, LIMITS) is Order.NOTHING
            assert decide(replace(now, may_search=False), LIMITS) is Order.STOP


def test_a_search_that_has_to_turn_the_other_way_is_ordered_anew() -> None:
    back = replace(STOWING, angle=None, running=Order.LOOK_BACK, search=Order.LOOK_BACK)
    assert decide(back, LIMITS) is Order.NOTHING
    turning = replace(back, search=Order.FIND_REFERENCE)
    assert decide(turning, LIMITS) is Order.FIND_REFERENCE
    assert decide(replace(turning, has_answer=False), LIMITS) is Order.NOTHING


@given(angles, st.floats(0.001, 0.05))
def test_the_gimbal_hears_exactly_the_order(angle: Radians, rate: float) -> None:
    move = Move(off_nadir_angle=angle, rate=RadiansPerSecond(rate))
    words = {
        move: ["move"],
        Order.STOP: ["stop"],
        Order.FIND_REFERENCE: ["search"],
        Order.LOOK_BACK: ["search"],
    }
    rates = {Order.FIND_REFERENCE: [SLOW], Order.LOOK_BACK: [SLOW * -1]}
    for order in (move, *Order):
        gimbal = Listener()
        carry_out(gimbal, order)
        assert gimbal.told == words.get(order, [])
        assert gimbal.moves == ([move] if order == move else [])
        assert gimbal.search_rates == (rates.get(order, []) if isinstance(order, Order) else [])


class Pair:
    """A loop in a stow, with the gimbal and the clock at hand."""

    def __init__(self) -> None:
        self.gimbal = Listener()
        self.clock = Hand()
        devices = MotionDevices(
            gimbal=self.gimbal, clock=self.clock, limits=LIMITS, fault_limits=FAULT_LIMITS
        )
        self.loop = MotionLoop(devices, "start")

    def step(self, *requests: ModeRequest) -> MotionReport:
        self.gimbal.told.clear()
        self.clock.now += Seconds(0.05)
        *_, report = self.loop.step(requests)
        assert isinstance(report, MotionReport)
        return report

    def stow(self, fault_number: int = 0) -> MotionReport:
        known = Knowledge(start="start", fault_number=fault_number)
        return self.step(ModeRequest(number=1, command=Stow(known=known)))


def test_a_stow_moves_at_once_if_the_motor_works() -> None:
    pair = Pair()
    pair.stow()
    assert pair.gimbal.told == ["move"]


def test_a_stow_stops_and_clears_before_it_moves() -> None:
    pair = Pair()
    pair.gimbal.motor = "overload"
    assert pair.step().last_fault == 1
    pair.stow(fault_number=1)
    assert pair.gimbal.told == ["stop", "clear", "move"]
    pair.step()
    assert pair.gimbal.told == ["move"]
    pair.gimbal.motor = "overload again"
    report = pair.step()
    assert (report.mode, report.last_fault, pair.gimbal.told) == (Mode.SAFE, 2, ["stop"])


def test_clearing_is_repeated_until_it_works_and_nothing_moves_before() -> None:
    pair = Pair()
    pair.gimbal.motor = "overload"
    pair.step()
    pair.gimbal.refused = {"clear"}
    (problem,) = pair.stow(fault_number=1).problems
    assert problem.text == "the gimbal does not forget its fault: clear was lost"
    assert pair.gimbal.told == ["stop", "clear", "stop"]
    pair.gimbal.refused = set()
    assert pair.step().problems == ()
    assert pair.gimbal.told == ["stop", "clear", "move"]


def test_a_motor_that_recovers_by_itself_can_fail_anew() -> None:
    pair = Pair()
    pair.gimbal.motor = "overload"
    pair.step()
    pair.gimbal.refused = {"clear"}
    pair.stow(fault_number=1)
    pair.gimbal.motor = None
    assert pair.step().faults == ()
    pair.gimbal.motor = "overload"
    assert (pair.step().mode, pair.gimbal.told) == (Mode.SAFE, ["stop"])


def test_a_lost_order_to_clear_does_not_hide_a_push() -> None:
    pair = Pair()
    pair.gimbal.motor = "overload"
    for _ in range(10):
        pair.step()
    pair.gimbal.refused = {"clear"}
    pair.stow(fault_number=1)
    pair.gimbal.where = Radians(0.52)
    report = pair.step()
    assert [fault.kind for fault in report.faults] == [Danger.UNORDERED_MOVEMENT]
    assert (report.mode, pair.gimbal.told) == (Mode.SAFE, ["stop"])


def test_a_gimbal_that_turns_on_in_safe_mode_is_a_danger() -> None:
    pair = Pair()
    pair.stow()
    pair.gimbal.refused = {"stop"}
    pair.step(ModeRequest(number=2, command=EnterSafeMode()))
    for i in range(12):
        pair.gimbal.where = Radians(0.5 + 0.002 * i)
        report = pair.step()
    assert [fault.kind for fault in report.faults] == [Danger.UNORDERED_MOVEMENT]


def test_the_gimbal_is_stopped_after_the_second_lost_order() -> None:
    pair = Pair()
    pair.stow()
    pair.gimbal.refused = {"move"}
    (problem,) = pair.step().problems
    assert problem.text == "the gimbal does not take orders: move was lost"
    assert problem.noticed_at == pair.clock.now
    assert pair.gimbal.told == ["move"]
    pair.step()
    assert pair.gimbal.told == ["move", "stop"]
    pair.gimbal.refused = set()
    pair.step()
    assert pair.gimbal.told == ["move"]


@pytest.mark.parametrize("uptime", [math.nan, math.inf, -math.inf, 9.9])
@pytest.mark.parametrize("refused", [set[str](), {"stop"}])
def test_the_gimbal_is_stopped_if_the_clock_fails(uptime: float, refused: set[str]) -> None:
    pair = Pair()
    pair.stow()
    pair.gimbal.refused = refused
    pair.gimbal.told.clear()
    pair.clock.now = Seconds(uptime)
    with pytest.raises(ValueError, match="the clock went from"):
        pair.loop.step([])
    assert pair.gimbal.told == ["stop"]


def test_a_lost_stop_is_repeated_at_every_step() -> None:
    pair = Pair()
    pair.stow()
    pair.gimbal.refused = {"stop"}
    assert pair.step(ModeRequest(number=2, command=EnterSafeMode())).mode is Mode.SAFE
    for _ in range(5):
        assert pair.gimbal.told == ["stop"]
        assert pair.step().mode is Mode.SAFE


def test_an_order_begins_a_search_again() -> None:
    pair = Pair()
    pair.gimbal.where = None
    pair.stow()
    pair.step()
    assert pair.gimbal.told == []
    known = Knowledge(start="start", fault_number=0)
    pair.step(ModeRequest(number=2, command=Stow(known=known)))
    assert pair.gimbal.told == ["search"]


def test_the_time_of_a_search_counts_from_the_first_attempt() -> None:
    pair = Pair()
    pair.gimbal.where = None
    pair.gimbal.refused = {"search"}
    pair.stow()
    first = pair.clock.now
    for _ in range(5):
        pair.step()
    pair.gimbal.refused = set()
    pair.clock.now = first + Seconds(99.9)
    assert pair.step().faults == ()
    pair.clock.now = first + Seconds(99.96)
    (fault,) = pair.step().faults
    assert fault.kind is GimbalFault.REFERENCE_NOT_FOUND
