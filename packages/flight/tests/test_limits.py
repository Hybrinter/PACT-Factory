"""Tests of the limits on every movement. The range and all times are invented, not measured."""

import math
from dataclasses import dataclass, replace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds
from pact.common.fixed_values import (
    MAX_GIMBAL_OBSERVING_RATE,
    MAX_GIMBAL_SEARCH_RATE,
    MAX_GIMBAL_STOW_RATE,
    MIN_GIMBAL_DRIVER_RATE,
)
from pact.flight.drivers.xdc import to_speed_steps
from pact.flight.motion.limits import (
    Limits,
    Move,
    limit_move,
    rate_near_end,
)

INVENTED = Limits(
    lowest=Radians(math.radians(1)),
    highest=Radians(math.radians(89)),
    tolerance=Radians(math.radians(0.1)),
    braking_time=Seconds(0.25),
    longest_search=Seconds(100.0),
)
FAST = RadiansPerSecond(1.0)
ANY_NUMBER = st.floats()


def made(field: str, value: float) -> Limits:
    values = {
        "lowest": 0.0,
        "highest": 1.5,
        "tolerance": 0.001,
        "braking_time": 0.25,
        "longest_search": 100.0,
    }
    values[field] = value
    return Limits(
        lowest=Radians(values["lowest"]),
        highest=Radians(values["highest"]),
        tolerance=Radians(values["tolerance"]),
        braking_time=Seconds(values["braking_time"]),
        longest_search=Seconds(values["longest_search"]),
    )


def limited(
    target: float, angle: float, highest_rate: RadiansPerSecond = MAX_GIMBAL_OBSERVING_RATE
) -> Move:
    wanted = Move(gimbal_angle=Radians(math.radians(target)), rate=FAST)
    move = limit_move(wanted, Radians(math.radians(angle)), highest_rate, INVENTED)
    assert move is not None
    return move


@dataclass(frozen=True, slots=True, kw_only=True)
class Stage:
    """A stage that obeys late. All times are in ticks of a hundredth of a second.

    The steps of `motion` last as long as `steps` says, over and over. In the first half of the time
    every order with a number that `reversals` divides heads for the other end; 0 means none.
    """

    steps: tuple[int, ...]
    dead_time: int
    lag: int
    reading_age: int
    speed_error: float
    reversals: int

    def braking_time(self) -> Seconds:
        ticks = max(self.steps) + self.dead_time + self.lag + self.reading_age
        return Seconds(ticks * TICK * self.speed_error)


TICK = 0.01


def limits_for(stage: Stage, rate_at_end: float) -> Limits:
    """Invent a tolerance that gives this rate, in degrees per second, at the ends of the range."""
    time = stage.braking_time()
    tolerance = Radians(math.radians(rate_at_end) * 4 * float(time))
    return replace(INVENTED, tolerance=tolerance, braking_time=time)


def driver_rate(rate: RadiansPerSecond) -> float:
    """Round like the driver, to whole hundredths of a degree per second."""
    return math.radians(to_speed_steps(rate) / 100)


def furthest_stop(
    stage: Stage, limits: Limits, highest_rate: RadiansPerSecond
) -> tuple[Radians, Radians]:
    """Turn towards the highest angle until long after the arrival.

    A stage with a lag that is told to stop still turns by its speed times the lag, once it has
    carried out all orders that are under way.

    Returns:
        The furthest that a stop at any moment would have ended, and where the stage is at last.
    """
    slowing = 4 * float(limits.braking_time)
    start = float(limits.highest) - float(highest_rate) * slowing - math.radians(1)
    angles, orders = [start] * (stage.reading_age + 1), [0.0] * (stage.dead_time + 1)
    speed, ordered, under_way, furthest = 0.0, 0.0, 0.0, start
    next_step, count = 0, 0
    ticks = round(slowing * 14 / TICK) + 400
    for tick in range(ticks):
        if tick == next_step:
            read = Radians(angles[-1 - stage.reading_age])
            is_reversal = tick < ticks / 2 and stage.reversals > 0 and count % stage.reversals == 0
            target = limits.lowest if is_reversal else limits.highest
            wanted = Move(gimbal_angle=target, rate=highest_rate)
            move = limit_move(wanted, read, highest_rate, limits)
            assert move is not None
            way = math.copysign(stage.speed_error, float(move.gimbal_angle - read))
            ordered = driver_rate(move.rate) * way
            next_step += stage.steps[count % len(stage.steps)]
            count += 1
        orders.append(ordered)
        obeyed = orders[-1 - stage.dead_time]
        under_way += (ordered - obeyed) * TICK
        speed += (obeyed - speed) * min(1.0, 1 / max(stage.lag, 1))
        angles.append(angles[-1] + speed * TICK)
        coasting = speed * max(stage.lag - 1, 0) * TICK
        furthest = max(furthest, angles[-1] + coasting + under_way)
    return Radians(furthest), Radians(angles[-1])


STAGES = st.builds(
    Stage,
    steps=st.lists(st.integers(1, 20), min_size=1, max_size=5).map(tuple),
    dead_time=st.integers(0, 50),
    lag=st.integers(0, 50),
    reading_age=st.integers(0, 10),
    speed_error=st.floats(1.0, 1.15),
    reversals=st.sampled_from([0, 0, 2, 5, 9]),
)
TYPICAL = Stage(steps=(5,), dead_time=4, lag=4, reading_age=10, speed_error=1.13, reversals=0)


@settings(max_examples=40, deadline=None)
@given(
    STAGES,
    st.floats(0.011, 0.49),
    st.sampled_from([MAX_GIMBAL_OBSERVING_RATE, MAX_GIMBAL_STOW_RATE]),
)
@example(TYPICAL, 0.1, MAX_GIMBAL_OBSERVING_RATE)
@example(replace(TYPICAL, dead_time=50, lag=50), 0.011, MAX_GIMBAL_OBSERVING_RATE)
@example(
    replace(TYPICAL, steps=(2,), dead_time=0, lag=50, reading_age=0),
    0.011,
    MAX_GIMBAL_OBSERVING_RATE,
)
@example(replace(TYPICAL, steps=(5, 5, 5, 40)), 0.02, MAX_GIMBAL_OBSERVING_RATE)
def test_a_stage_that_obeys_late_arrives_and_can_stop_in_time_at_any_moment(
    stage: Stage, rate_at_end: float, highest_rate: RadiansPerSecond
) -> None:
    limits = limits_for(stage, rate_at_end)
    furthest, last = furthest_stop(stage, limits, highest_rate)
    assert furthest <= limits.highest + limits.tolerance
    assert abs(last - limits.highest) <= limits.tolerance or stage.reversals > 0


@pytest.mark.parametrize("stage", [TYPICAL, replace(TYPICAL, dead_time=0, lag=50)])
def test_without_the_factor_the_simulated_stage_goes_too_far(stage: Stage) -> None:
    limits = limits_for(stage, 0.1)
    hasty = replace(limits, braking_time=limits.braking_time * 0.25)
    furthest, _ = furthest_stop(stage, hasty, MAX_GIMBAL_OBSERVING_RATE)
    assert furthest > limits.highest + limits.tolerance


def test_the_slowest_rate_is_the_smallest_step_of_the_driver() -> None:
    assert to_speed_steps(MIN_GIMBAL_DRIVER_RATE) == 1
    assert driver_rate(MIN_GIMBAL_DRIVER_RATE) == pytest.approx(float(MIN_GIMBAL_DRIVER_RATE))


def test_the_highest_rates_are_those_that_the_owner_was_shown() -> None:
    rates = [
        math.degrees(rate)
        for rate in (MAX_GIMBAL_OBSERVING_RATE, MAX_GIMBAL_STOW_RATE, MAX_GIMBAL_SEARCH_RATE)
    ]
    assert rates == pytest.approx([3, 2, 1])


@pytest.mark.parametrize(
    ("angle", "expected"), [(1, 0.1), (1.1, 0.2), (3, 2.1), (4, 3), (45, 3), (89, 0.1), (88, 1.1)]
)
def test_the_rate_falls_towards_both_ends(angle: float, expected: float) -> None:
    assert math.degrees(limited(60, angle).rate) == pytest.approx(expected)


@pytest.mark.parametrize("angle", [0.999, -5, -310, 89.001, 90, 95])
@pytest.mark.parametrize("target", [-10, 45, 90])
def test_outside_the_range_the_gimbal_creeps_back(angle: float, target: float) -> None:
    move = limited(target, angle)
    assert math.degrees(move.rate) == pytest.approx(0.1)
    assert INVENTED.lowest <= move.gimbal_angle <= INVENTED.highest


@given(st.floats(allow_nan=False, allow_infinity=False), st.floats(-10, 100))
def test_a_target_changes_only_if_it_is_outside_the_range(target: float, angle: float) -> None:
    wanted = Move(gimbal_angle=Radians(target), rate=FAST)
    move = limit_move(wanted, Radians(math.radians(angle)), MAX_GIMBAL_STOW_RATE, INVENTED)
    assert move is not None
    nearest = sorted((float(INVENTED.lowest), target, float(INVENTED.highest)))[1]
    assert float(move.gimbal_angle) == nearest
    assert 0 < float(move.rate) <= float(MAX_GIMBAL_STOW_RATE)


@given(ANY_NUMBER, ANY_NUMBER, ANY_NUMBER, ANY_NUMBER)
@example(1.0, 1.0, 1.0, math.nan)
@example(1.0, 1.0, 1.0, math.inf)
@example(1.0, 1.0, 1.0, 0.0)
@example(1.0, 1.0, math.inf, 1.0)
@example(1.0, 1.0, 0.0, 1.0)
@example(math.inf, 1.0, 1.0, 1.0)
@example(1.0, math.inf, 1.0, 1.0)
def test_only_usable_numbers_lead_to_a_movement(
    target: float, angle: float, rate: float, highest_rate: float
) -> None:
    wanted = Move(gimbal_angle=Radians(target), rate=RadiansPerSecond(rate))
    move = limit_move(wanted, Radians(angle), RadiansPerSecond(highest_rate), INVENTED)
    is_usable = all(math.isfinite(number) for number in (target, angle, rate, highest_rate))
    if is_usable and rate > 0 and highest_rate > 0:
        assert move is not None
        assert 0 < float(move.rate) <= min(rate, highest_rate)
    else:
        assert move is None


@given(st.floats(0, 2), st.floats(0, 2))
def test_more_room_never_means_a_lower_rate(one: float, other: float) -> None:
    near, far = sorted((one, other))
    assert rate_near_end(Radians(near), INVENTED) <= rate_near_end(Radians(far), INVENTED)
    expected = (one + math.radians(0.1)) / (4 * 0.25)
    assert float(rate_near_end(Radians(one), INVENTED)) == pytest.approx(expected)


@pytest.mark.parametrize(
    "field", ["lowest", "highest", "tolerance", "braking_time", "longest_search"]
)
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_limits_have_to_be_finite(field: str, value: float) -> None:
    with pytest.raises(ValueError, match="do not protect"):
        made(field, value)


@pytest.mark.parametrize("field", ["tolerance", "braking_time", "longest_search"])
@pytest.mark.parametrize("value", [0.0, -1.0])
def test_limits_have_to_be_positive(field: str, value: float) -> None:
    with pytest.raises(ValueError, match="do not protect"):
        made(field, value)


def test_a_search_has_to_fit_into_an_initialization() -> None:
    assert made("longest_search", 119.9).longest_search == Seconds(119.9)
    with pytest.raises(ValueError, match="do not protect"):
        made("longest_search", 120.0)


def test_the_range_has_to_be_wider_than_twice_the_tolerance() -> None:
    narrow = replace(INVENTED, highest=INVENTED.lowest + INVENTED.tolerance * 2.01)
    assert narrow.highest > narrow.lowest
    for width in (1.999, 0.0, -1.0):
        with pytest.raises(ValueError, match="do not protect"):
            replace(INVENTED, highest=INVENTED.lowest + INVENTED.tolerance * width)


@given(st.floats(0.001, 2), st.floats(0.01, 5))
@example(0.4999, 1.0)
@example(0.5001, 1.0)
@example(0.0101, 1.0)
@example(0.0099, 1.0)
def test_the_rate_at_an_end_is_neither_too_high_nor_too_low(rate: float, time: float) -> None:
    tolerance = Radians(math.radians(rate * 4 * time))
    if 0.01001 < rate < 0.49999:
        limits = replace(INVENTED, tolerance=tolerance, braking_time=Seconds(time))
        assert math.degrees(rate_near_end(Radians(0.0), limits)) == pytest.approx(rate)
    elif not 0.00999 < rate < 0.50001:
        with pytest.raises(ValueError, match="do not protect"):
            replace(INVENTED, tolerance=tolerance, braking_time=Seconds(time))
