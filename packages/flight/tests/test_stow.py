"""Tests of the stow. The range and all times are invented, not measured."""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.common.contracts.units import Radians, Seconds
from pact.flight.motion.limits import Limits
from pact.flight.motion.stow import is_at_stow, plan_stow

INVENTED = Limits(
    lowest=Radians(math.radians(2)),
    highest=Radians(math.radians(90)),
    tolerance=Radians(math.radians(0.1)),
    braking_time=Seconds(0.25),
    longest_search=Seconds(100.0),
)


@given(st.floats(-10, 110))
def test_every_stow_heads_for_ram_and_gets_slower_near_it(angle: float) -> None:
    move = plan_stow(Radians(math.radians(angle)), INVENTED)
    assert move is not None
    assert move.off_nadir_angle == INVENTED.highest
    room = max(0.0, min(angle - 2, 90 - angle))
    assert math.degrees(move.rate) == pytest.approx(min(2, room + 0.1))


@pytest.mark.parametrize("angle", [math.nan, math.inf, -math.inf])
def test_nothing_moves_from_an_unknown_angle(angle: float) -> None:
    assert plan_stow(Radians(angle), INVENTED) is None
    assert not is_at_stow(Radians(angle), INVENTED)


def test_a_stow_that_obeys_at_once_arrives_after_about_45_seconds() -> None:
    angle, steps = INVENTED.lowest, 0
    for _ in range(2000):
        if is_at_stow(angle, INVENTED):
            break
        move = plan_stow(angle, INVENTED)
        assert move is not None
        angle += move.rate * Seconds(0.05)
        steps += 1
    assert is_at_stow(angle, INVENTED)
    assert angle <= INVENTED.highest
    assert 43 < steps * 0.05 < 50


@given(st.floats(89.7, 90.3))
def test_only_angles_near_ram_count_as_there(angle: float) -> None:
    if abs(abs(angle - 90) - 0.1) > 1e-9:
        assert is_at_stow(Radians(math.radians(angle)), INVENTED) == (abs(angle - 90) < 0.1)
