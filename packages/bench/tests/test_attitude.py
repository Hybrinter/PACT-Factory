"""Tests of the simulated attitude, against the recording that it was made from.

`station_attitude.csv` holds how the station was turned at 96 moments, in degrees. Other code than
that of the simulator took them from the recording of MAXI (ISAS/JAXA), with the positions that NASA
published less than a day before instead of the simulated orbit.
"""

import csv
import math
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.world.attitude import attitude_between, true_attitude
from pact.common.contracts.orbit import Attitude
from pact.common.contracts.units import Radians, Seconds

FEBRUARY, AUGUST = 1769904000.0, 1785542400.0
MOUNT = 6.13

type Matrix = NDArray[np.float64]


def recorded() -> list[tuple[float, ...]]:
    with Path(__file__).with_name("station_attitude.csv").open(encoding="utf-8") as file:
        return [tuple(map(float, row)) for row in list(csv.reader(file))[1:]]


def axes(yaw: float, pitch: float, roll: float) -> Matrix:
    """Write forward, starboard and down of the turned body as columns, on level axes."""
    about_down = [[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]]
    about_starboard = [
        [math.cos(pitch), 0, math.sin(pitch)],
        [0, 1, 0],
        [-math.sin(pitch), 0, math.cos(pitch)],
    ]
    about_forward = [
        [1, 0, 0],
        [0, math.cos(roll), -math.sin(roll)],
        [0, math.sin(roll), math.cos(roll)],
    ]
    return np.array(about_down) @ np.array(about_starboard) @ np.array(about_forward)


def some_attitude(yaw: float, pitch: float, roll: float) -> Attitude:
    return Attitude(yaw=Radians(yaw), pitch=Radians(pitch), roll=Radians(roll))


ATTITUDES = st.builds(
    some_attitude,
    st.floats(-math.pi, math.pi),
    st.floats(-1.5, 1.5),
    st.floats(-math.pi, math.pi),
)


def axes_of(attitude: Attitude) -> Matrix:
    return axes(float(attitude.yaw), float(attitude.pitch), float(attitude.roll))


def degrees_apart(one: Matrix, other: Matrix) -> float:
    return math.degrees(2 * math.asin(min(1.0, float(np.linalg.norm(one - other)) / math.sqrt(8))))


@pytest.mark.parametrize("row", recorded(), ids=lambda row: f"{row[0]:.0f}")
def test_the_experiment_turns_like_the_station_after_a_fixed_correction(
    row: tuple[float, ...],
) -> None:
    station = axes(*map(math.radians, row[1:]))
    expected = station @ axes(0, math.radians(MOUNT), 0)
    assert degrees_apart(axes_of(true_attitude(Seconds(row[0]))), expected) < 0.1


def test_the_experiment_is_level_in_the_middle_but_not_always() -> None:
    attitudes = [true_attitude(Seconds(at)) for at in np.arange(FEBRUARY, AUGUST, 1200.0)]
    pitch = np.degrees([float(attitude.pitch) for attitude in attitudes])
    assert np.median(pitch) == pytest.approx(0, abs=0.05)
    assert np.percentile(pitch, [3, 97]) == pytest.approx([-2.6, 2.9], abs=0.2)


@given(moment=st.floats(FEBRUARY, AUGUST - 1))
def test_the_attitude_never_jumps(moment: float) -> None:
    now, soon = true_attitude(Seconds(moment)), true_attitude(Seconds(moment + 1))
    assert degrees_apart(axes_of(now), axes_of(soon)) < 0.2


@pytest.mark.parametrize("moment", [FEBRUARY - 1, AUGUST + 1, math.nan, math.inf])
def test_nothing_is_known_outside_the_recording(moment: float) -> None:
    with pytest.raises(ValueError, match="no attitude was recorded"):
        true_attitude(Seconds(moment))


@given(before=ATTITUDES, after=ATTITUDES)
def test_a_turn_starts_and_ends_where_it_should(before: Attitude, after: Attitude) -> None:
    for share, expected in ((0.0, before), (1.0, after)):
        reached = attitude_between(before, after, share)
        assert np.allclose(axes_of(reached), axes_of(expected), atol=1e-6)


@given(before=ATTITUDES, yaw=st.floats(-2, 2), share=st.floats(0, 1))
def test_a_turn_about_one_axis_stays_on_it(before: Attitude, yaw: float, share: float) -> None:
    after = Attitude(yaw=before.yaw + Radians(yaw), pitch=before.pitch, roll=before.roll)
    way = axes_of(attitude_between(before, after, share)) @ axes_of(before).T
    assert way[2, 2] == pytest.approx(1, abs=1e-6)
    turned_by = math.atan2(way[1, 0], way[0, 0])
    assert min(0, yaw) - 1e-6 <= turned_by <= max(0, yaw) + 1e-6


@given(before=ATTITUDES, yaw=st.floats(-2, 2))
def test_half_the_way_is_half_the_turn(before: Attitude, yaw: float) -> None:
    after = Attitude(yaw=before.yaw + Radians(yaw), pitch=before.pitch, roll=before.roll)
    half = axes_of(attitude_between(before, after, 0.5))
    assert np.allclose(half, axes(yaw / 2, 0, 0) @ axes_of(before), atol=1e-6)
