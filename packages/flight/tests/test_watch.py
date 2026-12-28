"""Tests of what `motion` remembers about the gimbal. All limits are invented."""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.common.contracts.devices import DeviceError
from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds
from pact.flight.motion.limits import Limits, Move
from pact.flight.motion.watch import (
    FaultLimits,
    Order,
    Reading,
    Watch,
    first_watch,
    forgive,
    has_drifted,
    note_failure,
    note_success,
    read,
    rest_anew,
    take_reading,
)

LIMITS = Limits(
    lowest=Radians(math.radians(2)),
    highest=Radians(math.radians(90)),
    tolerance=Radians(math.radians(0.1)),
    braking_time=Seconds(0.25),
    longest_search=Seconds(100.0),
)
FAULT_LIMITS = FaultLimits(longest_silence=Seconds(1.0), largest_drift=Radians(0.01))
MOVE = Move(off_nadir_angle=Radians(1.0), rate=RadiansPerSecond(0.01))

angles = st.floats(-0.1, 1.7).map(Radians)
times = st.floats(0, 1e6).map(Seconds)


class Stage:
    """Answers with fixed values. Orders are not tested here."""

    def __init__(self, angle: Radians | None, fault: str | None) -> None:
        self._angle = angle
        self._fault = fault

    def angle(self) -> Radians | None:
        return self._angle

    def fault(self) -> str | None:
        return self._fault

    def find_reference(self, rate: RadiansPerSecond) -> None:
        raise AssertionError(rate)

    def move(self, off_nadir_angle: Radians, rate: RadiansPerSecond) -> None:
        raise AssertionError(off_nadir_angle, rate)

    def stop(self) -> None:
        raise AssertionError

    def clear_fault(self) -> None:
        raise AssertionError


def look(watch: Watch, angle: Radians | None, uptime: float) -> Watch:
    reading = Reading(angle=angle, motor_fault=None)
    return take_reading(watch, reading, Seconds(uptime), LIMITS)


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf])
def test_limits_that_tell_nothing_apart_are_refused(value: float) -> None:
    with pytest.raises(ValueError, match="no fault from a disturbance"):
        FaultLimits(longest_silence=Seconds(value), largest_drift=Radians(1.0))
    with pytest.raises(ValueError, match="no fault from a disturbance"):
        FaultLimits(longest_silence=Seconds(1.0), largest_drift=Radians(value))


@given(st.floats(1e-6, 1e6), st.floats(1e-6, 1e6))
def test_every_positive_limit_is_accepted(silence: float, drift: float) -> None:
    limits = FaultLimits(longest_silence=Seconds(silence), largest_drift=Radians(drift))
    assert (limits.longest_silence, limits.largest_drift) == (silence, drift)


@given(st.none() | st.floats().map(Radians), st.none() | st.text())
def test_only_a_usable_angle_is_an_answer(angle: Radians | None, fault: str | None) -> None:
    if angle is not None and not math.isfinite(angle):
        with pytest.raises(DeviceError, match="impossible angle"):
            read(Stage(angle, fault))
    else:
        assert read(Stage(angle, fault)) == Reading(angle=angle, motor_fault=fault)


@given(times)
def test_a_watch_begins_without_knowledge(uptime: Seconds) -> None:
    watch = first_watch(uptime)
    assert watch.measured_at == uptime
    assert (watch.angle, watch.rate, watch.running) == (None, 0.0, Order.NOTHING)
    assert (watch.stopped_since, watch.rest_angle, watch.failed_since) == (None, None, None)
    assert (watch.failed_for, watch.trouble) == (0.0, "")


@given(angles, angles, st.floats(0.01, 10))
def test_the_rate_is_the_change_between_two_answers(
    first: Radians, then: Radians, passed: float
) -> None:
    before = look(first_watch(Seconds(0.0)), first, 1.0)
    assert (before.angle, before.rate, before.measured_at) == (first, 0.0, 1.0)
    after = look(before, then, 1.0 + passed)
    assert float(after.rate) == pytest.approx((then - first) / passed)
    assert look(before, then, 1.0).rate == RadiansPerSecond(0.0)
    assert look(after, None, 20.0).rate == RadiansPerSecond(0.0)


@given(angles, st.floats(-0.1, 0.1), st.floats(0, 1))
def test_only_a_gimbal_that_had_time_to_brake_can_drift(
    angle: Radians, push: float, waited: float
) -> None:
    turning = note_success(look(first_watch(Seconds(0.0)), angle, 1.0), MOVE, Seconds(1.0))
    assert turning.running == MOVE
    stopped = note_success(turning, Order.STOP, Seconds(2.0))
    assert stopped.running is Order.STOP
    waiting = look(stopped, angle, 2.0 + waited)
    assert (waiting.rest_angle == angle) == (Seconds(2.0 + waited) - Seconds(2.0) >= Seconds(0.25))
    pushed = look(waiting, angle + Radians(push), 3.5)
    has_rested = waiting.rest_angle is not None
    moved = abs(angle + Radians(push) - angle)
    assert has_drifted(pushed, FAULT_LIMITS) == (has_rested and moved > Radians(0.01))
    again = rest_anew(pushed, Seconds(3.5))
    assert (again.stopped_since, again.rest_angle) == (Seconds(3.5), None)
    assert not has_drifted(look(again, angle, 3.6), FAULT_LIMITS)
    assert look(again, angle, 3.8).rest_angle == angle
    assert look(pushed, None, 4.0).rest_angle is None
    assert not has_drifted(look(pushed, None, 4.0), FAULT_LIMITS)


@given(times, times)
def test_stopping_again_does_not_begin_a_new_rest(first: Seconds, then: Seconds) -> None:
    stopped = note_success(first_watch(Seconds(0.0)), Order.STOP, first)
    assert note_success(stopped, Order.STOP, then) == stopped
    assert note_success(stopped, Order.NOTHING, then) == stopped
    turning = note_success(stopped, Order.FIND_REFERENCE, then)
    assert (turning.stopped_since, turning.running) == (None, Order.FIND_REFERENCE)


@given(times, times)
def test_the_first_failure_in_a_row_counts(first: Seconds, then: Seconds) -> None:
    calm = look(first_watch(Seconds(0.0)), Radians(1.0), 0.0)
    resting = look(note_success(calm, Order.STOP, Seconds(0.0)), Radians(1.0), 1.0)
    failed = note_failure(resting, Order.STOP, "no answer", first)
    assert (failed.failed_since, failed.failed_for, failed.trouble) == (first, 0.0, "no answer")
    assert (failed.running, failed.rest_angle) == (Order.STOP, resting.rest_angle)
    again = note_failure(failed, MOVE, "nor this time", then)
    assert (again.failed_since, again.failed_for) == (first, then - first)
    assert again.trouble == "no answer"
    assert (again.running, again.stopped_since, again.rest_angle) == (Order.NOTHING, None, None)
    forgiven = forgive(failed)
    assert (forgiven.failed_since, forgiven.failed_for, forgiven.trouble) == (None, 0.0, "")
    assert (forgiven.running, forgiven.rest_angle) == (Order.NOTHING, resting.rest_angle)
    assert forgive(note_success(calm, MOVE, first)).running is Order.NOTHING
    healed = note_success(again, Order.NOTHING, then)
    assert (healed.failed_since, healed.failed_for, healed.trouble) == (None, 0.0, "")


@given(times, times)
def test_a_lost_order_to_stop_begins_the_rest_as_well(first: Seconds, then: Seconds) -> None:
    turning = note_success(first_watch(Seconds(0.0)), MOVE, Seconds(0.0))
    assert note_failure(turning, Order.NOTHING, "no answer", first).stopped_since is None
    failed = note_failure(turning, Order.STOP, "no answer", first)
    assert (failed.stopped_since, failed.running) == (first, MOVE)
    assert note_failure(failed, Order.STOP, "no answer", then).stopped_since == first
    assert note_success(failed, Order.STOP, then).stopped_since == first
