"""Tests of how attitude and mount decide where a gimbal angle looks."""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.common.contracts.orbit import Attitude
from pact.common.contracts.units import Radians
from pact.flight.tracking.geometry import gimbal_angle_at

MOUNT_PITCH_DEGREES = 7.99

type Matrix = np.ndarray[tuple[int, ...], np.dtype[np.float64]]


def turn(axis: int, degrees: float) -> Matrix:
    """Turn about one axis by a matrix, a way that the code in question does not take."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    one, other = (axis + 1) % 3, (axis + 2) % 3
    matrix = np.eye(3)
    matrix[one, one] = matrix[other, other] = c
    matrix[other, one], matrix[one, other] = s, -s
    return matrix


def turned(yaw: float, pitch: float, roll: float) -> tuple[Attitude, Matrix]:
    """Give the attitude of the station as a quaternion and as a matrix."""
    matrix = turn(2, yaw) @ turn(1, pitch) @ turn(0, roll)
    halves = [math.radians(degrees) / 2 for degrees in (yaw, pitch, roll)]
    (cy, cp, cr), (sy, sp, sr) = map(math.cos, halves), map(math.sin, halves)
    attitude = Attitude(
        w=cy * cp * cr + sy * sp * sr,
        x=cy * cp * sr - sy * sp * cr,
        y=cy * sp * cr + sy * cp * sr,
        z=sy * cp * cr - cy * sp * sr,
    )
    return attitude, matrix


def looks_at(gimbal_degrees: float, matrix: Matrix) -> tuple[float, float]:
    """Give the angle from true nadir at which the cameras look, and how far they look ahead."""
    angle = math.radians(gimbal_degrees)
    sight = np.array([math.cos(angle), 0, math.sin(angle)])
    ahead, _, down = (matrix @ turn(1, MOUNT_PITCH_DEGREES) @ sight).tolist()
    return math.degrees(math.acos(max(-1.0, min(1.0, down)))), ahead


def degrees_at(off_nadir: float, attitude: Attitude) -> float:
    return math.degrees(gimbal_angle_at(Radians(math.radians(off_nadir)), attitude))


@pytest.mark.parametrize(
    ("pitch", "expected"), [(-7.99, 45), (-6.13, 46.86), (-9.99, 43), (0, 52.99)]
)
def test_the_gimbal_makes_up_for_the_pitch_of_the_station(pitch: float, expected: float) -> None:
    assert degrees_at(45, turned(0, pitch, 0)[0]) == pytest.approx(expected)


@given(st.floats(10, 80), st.floats(-180, 180), st.floats(-30, 30), st.floats(-9, 9))
def test_the_cameras_look_at_the_wanted_angle_from_true_nadir(
    off_nadir: float, yaw: float, pitch: float, roll: float
) -> None:
    attitude, matrix = turned(yaw, pitch, roll)
    angle = degrees_at(off_nadir, attitude)
    seen, _ = looks_at(angle, matrix)
    assert seen == pytest.approx(off_nadir, abs=1e-6)
    assert looks_at(angle + 1, matrix)[0] < seen


@given(st.floats(5, 80), st.floats(-30, 30), st.floats(-4, 4))
def test_they_look_ahead_and_not_behind(off_nadir: float, pitch: float, roll: float) -> None:
    attitude, matrix = turned(0, pitch, roll)
    assert looks_at(degrees_at(off_nadir, attitude), matrix)[1] > 0


@given(st.floats(0, 16), st.floats(-30, 30), st.sampled_from([-1, 1]), st.floats(20, 60))
def test_a_station_that_rolls_too_far_gets_the_closest_angle(
    off_nadir: float, pitch: float, side: int, roll: float
) -> None:
    attitude, matrix = turned(0, pitch, side * roll)
    angle = degrees_at(off_nadir, attitude)
    before, seen, after = (looks_at(angle + step, matrix)[0] for step in (-1, 0, 1))
    assert off_nadir < seen < min(before, after)


def test_a_station_on_its_side_is_no_reason_to_fail() -> None:
    on_its_side = Attitude(w=math.sqrt(0.5), x=math.sqrt(0.5), y=0.0, z=0.0)
    assert math.isfinite(degrees_at(45, on_its_side))
