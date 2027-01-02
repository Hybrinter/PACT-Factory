"""Tests of the simulated stage, against angles and times worked out by hand.

The stage used here turns at most 2 degrees per second between hard stops at -5 and 95 degrees. Its
mark is at 3 degrees, and its motor may run for 120 s and then needs a pause of 1 s. These numbers
are invented, except where a test uses the real step of the encoder.
"""

import math
from collections.abc import Callable
from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.bench.world.clock import SimulatedClock
from pact.bench.world.gimbal import Mechanics, SimulatedGimbal
from pact.common.contracts.devices import DeviceError
from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds
from pact.flight.drivers import xdc


def angle(degrees: float) -> Radians:
    return Radians(math.radians(degrees))


def rate(degrees_per_second: float) -> RadiansPerSecond:
    return RadiansPerSecond(math.radians(degrees_per_second))


STAGE = Mechanics(
    front_stop=angle(-5),
    back_stop=angle(95),
    reference=angle(3),
    highest_rate=rate(2),
    encoder_step=angle(0.0025),
    longest_run=Seconds(120.0),
    shortest_pause=Seconds(1.0),
)


class Bench:
    """A stage, its clock, and its state in degrees."""

    def __init__(self, resting: float, mechanics: Mechanics = STAGE) -> None:
        self.clock = SimulatedClock(Seconds(0.0), Seconds(0.0))
        self.gimbal = SimulatedGimbal(mechanics, self.clock, angle(resting))

    def wait(self, seconds: float) -> None:
        self.clock.advance(Seconds(seconds))

    def degrees(self) -> float:
        return math.degrees(self.gimbal.true_angle())


def referenced(start: float, mechanics: Mechanics = STAGE) -> Bench:
    """Rest at a given angle, with a known reference."""
    bench = Bench(float(math.degrees(mechanics.reference)), mechanics)
    bench.gimbal.find_reference(rate(-1))
    assert bench.gimbal.angle() is not None
    for _ in range(2):
        bench.gimbal.move(angle(start), rate(2))
        bench.wait(60)
        assert bench.gimbal.fault() is None
    assert bench.degrees() == pytest.approx(start)
    return bench


def test_a_move_takes_its_time_and_ends_at_its_target() -> None:
    bench = referenced(10)
    bench.gimbal.move(angle(70), rate(1.5))
    bench.wait(20)
    assert bench.degrees() == pytest.approx(40)
    bench.wait(19.875)
    assert bench.degrees() == pytest.approx(69.8125)
    bench.wait(0.25)
    assert bench.gimbal.true_angle() == angle(70)
    bench.wait(1000)
    assert bench.gimbal.true_angle() == angle(70)
    assert bench.gimbal.fault() is None
    assert bench.gimbal.stop_contacts() == 0


def test_no_order_makes_it_faster_than_it_is() -> None:
    bench = referenced(90)
    bench.gimbal.move(angle(0), rate(50))
    bench.wait(10)
    assert bench.degrees() == pytest.approx(70)
    bench.gimbal.find_reference(rate(50))
    bench.wait(5)
    assert bench.degrees() == pytest.approx(80)


@pytest.mark.parametrize(
    ("resting", "speed", "duration"),
    [
        (10, -1, 7),
        (10, -0.5, 14),
        (0, 1, 3),
        (0, -1, 13),
        (-5, -1, 8),
        (95, 1, 92),
        (90, 1, 97),
    ],
)
def test_a_search_turns_round_at_a_stop_and_ends_at_the_mark(
    resting: float, speed: float, duration: float
) -> None:
    bench = Bench(resting)
    bench.gimbal.find_reference(rate(speed))
    bench.wait(duration - 0.125)
    assert bench.gimbal.angle() is None
    assert bench.degrees() != pytest.approx(3)
    bench.wait(0.25)
    assert bench.gimbal.angle() == pytest.approx(angle(3), abs=math.radians(0.00126))
    bench.wait(1000)
    assert bench.gimbal.true_angle() == angle(3)
    assert bench.gimbal.stop_contacts() == 0
    assert bench.gimbal.fault() is None


def test_a_search_in_the_wrong_direction_can_take_too_long() -> None:
    bench = Bench(10)
    bench.gimbal.find_reference(rate(1))
    bench.wait(85)
    assert bench.degrees() == pytest.approx(95)
    bench.wait(34.875)
    assert bench.gimbal.fault() is None
    bench.wait(100)
    assert bench.degrees() == pytest.approx(60)
    assert bench.gimbal.fault() == "the motor ran for too long without a pause"
    assert bench.gimbal.angle() is None


@pytest.mark.parametrize("reference", [-6, 96])
def test_a_mark_behind_a_stop_is_never_found(reference: float) -> None:
    bench = Bench(0, replace(STAGE, reference=angle(reference)))
    bench.gimbal.find_reference(rate(-2))
    bench.wait(119.875)
    assert bench.gimbal.fault() is None
    bench.wait(0.125)
    assert bench.gimbal.fault() is not None
    assert bench.gimbal.angle() is None
    assert bench.degrees() == pytest.approx(30)


@pytest.mark.parametrize("reference", [-5, 95])
def test_a_mark_exactly_at_a_stop_is_found(reference: float) -> None:
    bench = Bench(45, replace(STAGE, reference=angle(reference)))
    bench.gimbal.find_reference(rate(reference))
    bench.wait(25.125)
    assert bench.gimbal.angle() is not None


@pytest.mark.parametrize(
    ("target", "contacts"), [(-4.999, 0), (-5, 1), (-110, 1), (94.999, 0), (95, 1), (290, 1)]
)
def test_only_a_move_that_reaches_a_stop_is_a_contact(target: float, contacts: int) -> None:
    bench = referenced(45)
    bench.gimbal.move(angle(target), rate(2))
    bench.wait(24.875)
    assert bench.gimbal.stop_contacts() == 0
    bench.wait(0.25)
    assert bench.gimbal.stop_contacts() == contacts
    assert bench.degrees() == pytest.approx(max(-5, min(95, target)))


@given(st.floats(0, 90), st.floats(-20, 110))
def test_every_move_ends_at_its_target_or_with_a_contact(start: float, target: float) -> None:
    bench = referenced(start)
    bench.gimbal.move(angle(target), rate(2))
    bench.wait(50)
    assert bench.gimbal.stop_contacts() == (target <= -5 or target >= 95)
    assert bench.degrees() == pytest.approx(max(-5, min(95, target)))


def test_pushing_on_is_one_contact_and_ends_with_a_fault() -> None:
    bench = referenced(5)
    for _ in range(100):
        bench.gimbal.move(angle(-30), rate(1))
        bench.wait(1)
        assert bench.gimbal.fault() is None
    assert bench.gimbal.stop_contacts() == 1
    bench.wait(19.875)
    assert bench.gimbal.fault() is None
    bench.wait(0.25)
    assert bench.gimbal.fault() is not None
    assert bench.gimbal.true_angle() == angle(-5)
    assert bench.gimbal.stop_contacts() == 1


def test_coming_back_to_a_stop_is_another_contact() -> None:
    bench = referenced(0)
    for target in (-5, -5, -4, -5):
        bench.gimbal.move(angle(target), rate(2))
        bench.wait(5)
        assert bench.gimbal.true_angle() == angle(target)
    assert bench.gimbal.stop_contacts() == 2


def test_a_stage_that_rests_at_a_stop_can_still_push_against_it() -> None:
    bench = Bench(-5, replace(STAGE, reference=angle(-5)))
    bench.gimbal.find_reference(rate(-1))
    assert bench.gimbal.stop_contacts() == 0
    bench.gimbal.move(angle(-6), rate(2))
    assert bench.gimbal.stop_contacts() == 1


def test_a_swing_from_one_stop_to_the_other_is_a_contact_at_each() -> None:
    bench = referenced(0)
    for target in (-5, 95, -5):
        bench.gimbal.move(angle(target), rate(2))
        bench.wait(55)
    assert bench.gimbal.stop_contacts() == 3


def test_a_stage_just_switched_on_has_all_its_time() -> None:
    bench = Bench(90)
    bench.wait(0.5)
    bench.gimbal.find_reference(rate(0.5))
    bench.wait(119.875)
    assert bench.gimbal.fault() is None
    bench.wait(0.125)
    assert bench.gimbal.fault() is not None


def test_new_orders_do_not_give_the_motor_a_pause() -> None:
    bench = referenced(90, replace(STAGE, longest_run=Seconds(46.0)))
    bench.gimbal.move(angle(0), rate(1))
    bench.wait(40)
    bench.gimbal.move(angle(90), rate(1))
    bench.wait(5.875)
    assert bench.gimbal.fault() is None
    bench.wait(10)
    assert bench.gimbal.fault() is not None
    assert bench.degrees() == pytest.approx(56)
    assert bench.gimbal.stop_contacts() == 0


@pytest.mark.parametrize("rest", [0, 0.875, 1, 9])
@pytest.mark.parametrize("target", [50, 0])
def test_only_a_long_rest_gives_the_motor_a_pause(rest: float, target: float) -> None:
    is_pause = rest >= 1
    bench = referenced(90, replace(STAGE, longest_run=Seconds(46.0)))
    bench.gimbal.move(angle(target), rate(1))
    bench.wait(40)
    bench.gimbal.stop()
    bench.wait(rest)
    bench.gimbal.stop()
    bench.gimbal.move(angle(90), rate(1))
    bench.wait(41)
    assert (bench.gimbal.fault() is None) == is_pause
    assert bench.degrees() == pytest.approx(90 if is_pause else 56 - rest)


def test_a_rest_begins_when_the_stage_arrives_and_not_when_someone_looks() -> None:
    bench = referenced(90, replace(STAGE, longest_run=Seconds(46.0)))
    bench.gimbal.move(angle(50), rate(1))
    bench.wait(41)
    bench.gimbal.move(angle(90), rate(1))
    bench.wait(41)
    assert bench.gimbal.fault() is None


def test_an_order_to_stay_does_not_end_a_rest() -> None:
    bench = referenced(0)
    for _ in range(200):
        bench.gimbal.move(angle(0), rate(1))
        bench.wait(0.5)
    bench.gimbal.move(angle(10), rate(1))
    bench.wait(10)
    assert bench.gimbal.fault() is None
    assert bench.degrees() == pytest.approx(10)


def test_an_order_to_stay_ends_a_movement_without_a_pause() -> None:
    bench = referenced(90, replace(STAGE, longest_run=Seconds(46.0)))
    bench.gimbal.move(angle(0), rate(1))
    bench.wait(40)
    bench.gimbal.move(bench.gimbal.true_angle(), rate(1))
    bench.gimbal.move(angle(90), rate(1))
    bench.wait(10)
    assert bench.gimbal.fault() is not None
    assert bench.degrees() == pytest.approx(56)


@pytest.mark.parametrize("speed", [0.1, 0.125, 0.3])
def test_following_a_target_in_small_steps_is_one_long_run(speed: float) -> None:
    bench = referenced(90)
    for step in range(1, 120):
        bench.gimbal.move(angle(90 - step * speed), rate(speed))
        bench.wait(1)
        assert bench.gimbal.fault() is None
    bench.gimbal.move(angle(0), rate(speed))
    bench.wait(1)
    assert bench.gimbal.fault() is not None


def test_a_motor_without_time_left_does_not_turn_at_all() -> None:
    bench = referenced(90, replace(STAGE, longest_run=Seconds(46.0)))
    bench.gimbal.move(angle(44.5), rate(1))
    bench.wait(46.25)
    assert bench.gimbal.fault() is None
    bench.gimbal.move(angle(90), rate(1))
    assert bench.gimbal.true_angle() == pytest.approx(angle(44.5))
    assert bench.gimbal.fault() is not None


def test_a_fault_returns_if_the_motor_gets_no_pause() -> None:
    bench = Bench(10)
    bench.gimbal.find_reference(rate(1))
    bench.wait(120)
    bench.gimbal.clear_fault()
    bench.gimbal.find_reference(rate(-1))
    assert bench.gimbal.fault() is not None
    bench.wait(1)
    bench.gimbal.clear_fault()
    bench.gimbal.find_reference(rate(-1))
    assert bench.gimbal.fault() is None


@pytest.mark.parametrize("start", [5, 9.7, 28.3])
def test_a_move_that_just_reaches_a_stop_is_a_contact(start: float) -> None:
    bench = referenced(start)
    bench.gimbal.move(angle(-5), rate(1))
    bench.wait(start + 5)
    bench.gimbal.stop()
    assert bench.gimbal.stop_contacts() == 1


@pytest.mark.parametrize("resting", [2, 0, -4.9])
def test_a_search_may_need_all_the_time_there_is(resting: float) -> None:
    bench = Bench(resting, replace(STAGE, longest_run=Seconds(13 + resting)))
    bench.gimbal.find_reference(rate(-1))
    bench.wait(200)
    assert bench.gimbal.angle() is not None
    assert bench.gimbal.fault() is None


def test_orders_that_move_nothing_are_no_new_contact() -> None:
    bench = referenced(0)
    bench.gimbal.move(angle(-5), rate(1))
    bench.wait(5)
    bench.gimbal.move(angle(-4), rate(1))
    bench.gimbal.move(angle(-6), rate(1))
    bench.wait(1)
    bench.gimbal.find_reference(rate(-1))
    bench.gimbal.move(angle(-5), rate(1))
    bench.wait(1)
    assert bench.gimbal.stop_contacts() == 1


def test_a_move_refused_during_a_search_does_not_end_it() -> None:
    bench = Bench(10)
    bench.gimbal.find_reference(rate(-1))
    bench.wait(3)
    with pytest.raises(DeviceError, match="reference"):
        bench.gimbal.move(angle(90), rate(1))
    bench.wait(4)
    assert bench.gimbal.angle() is not None


@given(
    st.floats(0, 90),
    st.floats(-20, 110),
    st.floats(0.1, 3),
    st.lists(st.floats(0, 40), max_size=8),
)
def test_looking_changes_nothing(
    start: float, target: float, speed: float, waits: list[float]
) -> None:
    watched, unwatched = referenced(start), referenced(start)
    for bench in (watched, unwatched):
        bench.gimbal.move(angle(target), rate(speed))
    for wait in waits:
        watched.wait(wait)
        unwatched.wait(wait)
        watched.gimbal.true_angle()
    assert watched.gimbal.true_angle() == unwatched.gimbal.true_angle()
    assert watched.gimbal.stop_contacts() == unwatched.gimbal.stop_contacts()
    assert watched.gimbal.fault() == unwatched.gimbal.fault()


@given(st.floats(-5, 95), st.floats(0.01, 2) | st.floats(-2, -0.01), st.floats(0, 300))
def test_a_search_never_leaves_the_range(resting: float, speed: float, wait: float) -> None:
    bench = Bench(resting)
    bench.gimbal.find_reference(rate(speed))
    bench.wait(wait)
    assert -5.000001 <= bench.degrees() <= 95.000001
    known = bench.gimbal.angle() is not None
    assert known == (bench.gimbal.true_angle() == STAGE.reference)


@given(st.floats(0, 90))
def test_the_encoder_sees_only_whole_steps(target: float) -> None:
    bench = referenced(target)
    seen = bench.gimbal.angle()
    assert seen is not None
    steps = math.degrees(seen) / 0.0025
    assert steps == pytest.approx(round(steps), abs=1e-6)
    assert abs(seen - bench.gimbal.true_angle()) <= angle(0.00125001)


@given(st.floats(0, 90))
def test_with_the_real_encoder_the_driver_and_the_simulation_count_alike(target: float) -> None:
    step = xdc.to_radians(1)
    assert step == pytest.approx(math.tau / 129_600)
    bench = referenced(target, replace(STAGE, encoder_step=step))
    seen = bench.gimbal.angle()
    assert seen is not None
    assert xdc.to_radians(xdc.to_counts(seen)) == pytest.approx(seen, abs=1e-12)
    assert abs(seen - bench.gimbal.true_angle()) <= 0.500001 * step


@given(st.floats(0, 30))
def test_a_power_cut_holds_the_angle_and_forgets_the_reference(moved: float) -> None:
    bench = referenced(10)
    bench.gimbal.move(angle(90), rate(1))
    bench.wait(moved)
    bench.gimbal.cut_power()
    bench.wait(100)
    assert bench.degrees() == pytest.approx(10 + moved)
    assert bench.gimbal.angle() is None
    with pytest.raises(DeviceError, match="reference"):
        bench.gimbal.move(angle(90), rate(1))


def test_a_power_cut_ends_a_search_and_a_fault() -> None:
    bench = Bench(40)
    bench.gimbal.find_reference(rate(-1))
    bench.wait(10)
    bench.gimbal.cut_power()
    bench.wait(100)
    assert bench.degrees() == pytest.approx(30)
    bench.gimbal.switch_motor_off("too hot")
    bench.gimbal.cut_power()
    assert bench.gimbal.fault() is None


def test_a_restarted_computer_does_not_stop_the_stage() -> None:
    bench = Bench(40)
    bench.gimbal.find_reference(rate(-1))
    bench.wait(10)
    bench.clock.restart()
    bench.wait(10)
    assert bench.degrees() == pytest.approx(20)


@given(st.text(), st.floats(0, 30))
def test_a_motor_that_is_off_turns_again_only_after_a_new_order(reason: str, moved: float) -> None:
    bench = referenced(10)
    bench.gimbal.move(angle(90), rate(1))
    bench.wait(moved)
    bench.gimbal.switch_motor_off(reason)
    bench.wait(10)
    bench.gimbal.stop()
    assert bench.gimbal.fault() == reason
    with pytest.raises(DeviceError, match="motor is off"):
        bench.gimbal.move(angle(90), rate(1))
    with pytest.raises(DeviceError, match="motor is off"):
        bench.gimbal.find_reference(rate(-1))
    bench.gimbal.clear_fault()
    bench.wait(10)
    assert bench.gimbal.fault() is None
    assert bench.degrees() == pytest.approx(10 + moved)
    bench.gimbal.move(angle(90), rate(1))
    bench.wait(10)
    assert bench.degrees() == pytest.approx(20 + moved)


@given(st.sampled_from([SimulatedGimbal.stop, SimulatedGimbal.clear_fault]), st.floats(0.125, 36))
def test_these_orders_end_a_movement_where_it_is(
    end: Callable[[SimulatedGimbal], None], moved: float
) -> None:
    bench = Bench(40)
    bench.gimbal.find_reference(rate(-1))
    bench.wait(moved)
    end(bench.gimbal)
    bench.wait(10)
    assert bench.degrees() == pytest.approx(40 - moved)
    assert bench.gimbal.angle() is None


@pytest.mark.parametrize(
    ("target", "speed"), [(90, 0), (90, -1), (90, math.nan), (90, math.inf), (math.nan, 1)]
)
def test_a_senseless_move_is_refused_and_changes_nothing(target: float, speed: float) -> None:
    bench = referenced(10)
    bench.gimbal.move(angle(50), rate(1))
    with pytest.raises(ValueError, match="cannot move"):
        bench.gimbal.move(angle(target), rate(speed))
    bench.wait(10)
    assert bench.degrees() == pytest.approx(20)


@pytest.mark.parametrize("speed", [0, math.nan, math.inf, -math.inf])
def test_a_senseless_search_is_refused(speed: float) -> None:
    with pytest.raises(ValueError, match="cannot search"):
        Bench(10).gimbal.find_reference(rate(speed))


@pytest.mark.parametrize(
    "mechanics",
    [
        replace(STAGE, highest_rate=rate(0)),
        replace(STAGE, encoder_step=angle(0)),
        replace(STAGE, longest_run=Seconds(0.0)),
        replace(STAGE, longest_run=Seconds(math.nan)),
        replace(STAGE, shortest_pause=Seconds(0.0)),
        replace(STAGE, encoder_step=Radians(math.inf)),
    ],
)
def test_a_stage_without_abilities_is_refused(mechanics: Mechanics) -> None:
    with pytest.raises(ValueError, match="have to be positive"):
        Bench(10, mechanics)


@pytest.mark.parametrize(
    ("resting", "mechanics"),
    [
        (-5.01, STAGE),
        (95.01, STAGE),
        (math.nan, STAGE),
        (-5, replace(STAGE, back_stop=angle(-5))),
        (0, replace(STAGE, front_stop=Radians(-math.inf))),
        (0, replace(STAGE, front_stop=angle(5), back_stop=angle(-5))),
    ],
)
def test_a_stage_rests_between_two_separate_stops(resting: float, mechanics: Mechanics) -> None:
    with pytest.raises(ValueError, match="cannot rest"):
        Bench(resting, mechanics)


@given(st.floats(-4, 94), st.floats(-4, 94), st.floats(0.1, 2), st.floats(0.01, 60))
def test_the_true_rate_is_how_fast_the_angle_changes(
    start: float, target: float, speed: float, seconds: float
) -> None:
    """Also during a search that turns round at a stop. A stage at rest does not turn."""
    for search in (False, True):
        bench = referenced(start)
        bench.wait(2)
        if search:
            bench.gimbal.cut_power()
            bench.gimbal.find_reference(rate(math.copysign(speed, target - start)))
        else:
            bench.gimbal.move(angle(target), rate(speed))
        bench.wait(seconds)
        before, turning = bench.degrees(), math.degrees(bench.gimbal.true_rate())
        bench.wait(1e-4)
        turned = (bench.degrees() - before) / 1e-4
        ends = (-5, 95, target, 3)
        if min(abs(before - end) for end in ends) > 1e-3:
            assert turning == pytest.approx(turned, abs=1e-3)
        assert abs(turning) <= 2
    bench = referenced(start)
    assert bench.gimbal.true_rate() == RadiansPerSecond(0.0)
