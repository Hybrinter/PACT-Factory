"""Tests of the simulated clocks."""

import math

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from pact.bench.world.clock import SimulatedClock
from pact.common.contracts.units import Seconds

DURATIONS = st.floats(0, 1e6).map(Seconds)


@given(
    first_utc=DURATIONS, error=st.floats(-100, 100).map(Seconds), before=DURATIONS, after=DURATIONS
)
@example(first_utc=Seconds(0.0), error=Seconds(0.0), before=Seconds(0.0), after=Seconds(2**-14))
def test_a_restart_sets_back_the_uptime_and_nothing_else(
    first_utc: Seconds, error: Seconds, before: Seconds, after: Seconds
) -> None:
    clock = SimulatedClock(first_utc, error)
    clock.advance(before)
    assert clock.uptime() == pytest.approx(before, abs=1e-6)
    clock.restart()
    assert clock.uptime() == 0
    clock.advance(after)
    assert clock.elapsed() == pytest.approx(before + after, abs=1e-6)
    assert clock.uptime() == pytest.approx(after, abs=1e-6)
    assert clock.true_utc() == pytest.approx(first_utc + before + after, abs=1e-6)
    assert clock.utc() == pytest.approx(clock.true_utc() + error, abs=1e-6)


def test_many_short_steps_add_up_exactly() -> None:
    clock = SimulatedClock(Seconds(0.0), Seconds(0.0))
    for _ in range(1000):
        clock.advance(Seconds(0.1))
    assert clock.elapsed() == 100


def test_the_computer_can_be_wrong_about_the_date() -> None:
    clock = SimulatedClock(Seconds(1000.0), Seconds(2.0))
    clock.advance(Seconds(0.5))
    assert (clock.true_utc(), clock.utc()) == (1000.5, 1002.5)


@given(st.floats(max_value=0, exclude_max=True) | st.sampled_from([math.inf, math.nan]))
def test_time_goes_only_forward(duration: float) -> None:
    clock = SimulatedClock(Seconds(0.0), Seconds(0.0))
    with pytest.raises(ValueError, match="advance"):
        clock.advance(Seconds(duration))
    assert clock.elapsed() == 0
