"""Tests of the replayed station and of the experiment on it, by geometry of their own."""

import dataclasses
import datetime as dt
from importlib import resources

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.world.attitude import recorded_turns, turned_by
from pact.bench.world.flight_records import RecordedAttitude, read_orbit
from pact.bench.world.orbit import (
    MountError,
    TrueOrbit,
    experiment_state,
    replayed_orbit,
    replayed_period,
    true_state,
)
from pact.bench.world.propagation import day_states
from pact.common.contracts.orbit import Attitude, StationState
from pact.common.contracts.units import Degrees, Radians, Seconds
from pact.flight.tracking.geometry import gimbal_angle_at

DAY = 86400.0
FIRST = dt.datetime(2026, 2, 1, tzinfo=dt.UTC).timestamp()
LAST = dt.datetime(2026, 8, 1, tzinfo=dt.UTC).timestamp()
LEVEL = Attitude(w=1, x=0, y=0, z=0)
FLIGHT = read_orbit(
    (resources.files("pact.bench.world") / "records" / "orbit.csv").read_text(encoding="utf-8")
)
REPLAYED = replayed_orbit()
RIGHT = MountError(yaw=Degrees(0), pitch=Degrees(0), roll=Degrees(0))
ERRORS = st.floats(-0.5, 0.5).map(Degrees)
ANGLES = st.floats(-89, 89).map(Degrees)


def matrix(yaw: float, pitch: float, roll: float) -> NDArray[np.float64]:
    """Turn by yaw, pitch and roll, as aircraft do."""
    (a, b, c), (d, e, f) = (
        np.cos(np.radians([yaw, pitch, roll])),
        np.sin(np.radians([yaw, pitch, roll])),
    )
    return (
        np.array([[a, -d, 0], [d, a, 0], [0, 0, 1]])
        @ np.array([[b, 0, e], [0, 1, 0], [-e, 0, b]])
        @ np.array([[1, 0, 0], [0, c, -f], [0, f, c]])
    )


def turned(attitude: Attitude, vector: NDArray[np.float64]) -> NDArray[np.float64]:
    """Turn a vector by a quaternion."""
    axis = np.array([attitude.x, attitude.y, attitude.z])
    across = 2 * np.cross(axis, vector)
    result: NDArray[np.float64] = vector + attitude.w * across + np.cross(axis, across)
    return result


def angles_of(attitude: Attitude) -> list[float]:
    """Read yaw, pitch and roll in degrees from where the axes point."""
    forward, starboard, down = (turned(attitude, axis) for axis in np.eye(3))
    yaw, roll = np.arctan2(forward[1], forward[0]), np.arctan2(starboard[2], down[2])
    return [float(angle) for angle in np.degrees([yaw, -np.arcsin(forward[2]), roll])]


def steady(attitude: Attitude) -> TrueOrbit:
    """Keep the real flight, with the station always turned the same way."""
    turn = np.array([[attitude.w, attitude.x, attitude.y, attitude.z]])
    record = RecordedAttitude(moments=np.array([FIRST]), turns=turn, is_unseen=np.array([False]))
    return TrueOrbit(flight=FLIGHT, attitude=record, element_sets=())


def vectors(state: StationState) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    place, speed = state.position, state.velocity
    return (
        np.array([place.x, place.y, place.z], dtype=np.float64),
        np.array([speed.x, speed.y, speed.z], dtype=np.float64),
    )


@given(yaw=ANGLES, pitch=ANGLES, roll=ANGLES, then=st.tuples(ANGLES, ANGLES, ANGLES))
def test_turns_follow_each_other(
    yaw: Degrees, pitch: Degrees, roll: Degrees, then: tuple[Degrees, Degrees, Degrees]
) -> None:
    once = turned_by(LEVEL, yaw, pitch, roll)
    first = matrix(float(yaw), float(pitch), float(roll))
    assert np.column_stack([turned(once, axis) for axis in np.eye(3)]) == pytest.approx(
        first, abs=1e-9
    )
    twice = turned_by(once, *then)
    both = first @ matrix(*(float(angle) for angle in then))
    assert np.column_stack([turned(twice, axis) for axis in np.eye(3)]) == pytest.approx(
        both, abs=1e-9
    )


@pytest.mark.parametrize(
    ("station", "experiment"),
    [
        ((-3.50, -6.12, 0.18), (-3.48, 1.87, 0.18)),
        ((176.54, -6.37, -0.22), (176.51, 1.62, -0.22)),
        ((-3.50, -8.80, 0.0), (-3.50, -0.81, 0.0)),
    ],
)
def test_the_mount_makes_the_experiment_about_level(
    station: tuple[float, float, float], experiment: tuple[float, float, float]
) -> None:
    yaw, pitch, roll = (Degrees(angle) for angle in station)
    orbit = steady(turned_by(LEVEL, yaw, pitch, roll))
    found = experiment_state(orbit, RIGHT, Seconds(FIRST))
    assert angles_of(found.station.attitude) == pytest.approx(station, abs=1e-6)
    assert angles_of(found.attitude) == pytest.approx(experiment, abs=0.011)


@settings(deadline=None)
@given(minutes=st.integers(0, 179 * 24 * 60), off_nadir=st.floats(10, 80))
def test_flight_finds_true_nadir_however_the_station_really_flew(
    minutes: int, off_nadir: float
) -> None:
    """Take every recorded attitude to the same day, as flying a new day each time is slow."""
    (turn,) = recorded_turns(REPLAYED.attitude, np.array([FIRST + DAY + minutes * 60.0])).tolist()
    w, x, y, z = turn
    found = experiment_state(steady(Attitude(w=w, x=x, y=y, z=z)), RIGHT, Seconds(FIRST + DAY))
    wanted = Radians(float(np.radians(off_nadir)))
    angle = float(gimbal_angle_at(wanted, found.station.attitude))
    sight = turned(found.attitude, np.array([np.cos(angle), 0, np.sin(angle)]))
    assert float(np.degrees(np.arccos(sight[2]))) == pytest.approx(off_nadir, abs=1e-6)


@settings(deadline=None)
@given(yaw=ERRORS, pitch=ERRORS, roll=ERRORS)
def test_a_mount_error_turns_the_view(yaw: Degrees, pitch: Degrees, roll: Degrees) -> None:
    orbit = steady(turned_by(LEVEL, Degrees(-3.5), Degrees(-6.1), Degrees(1.0)))
    error = MountError(yaw=yaw, pitch=pitch, roll=roll)
    found = experiment_state(orbit, error, Seconds(FIRST + 60))
    assert found.station == true_state(orbit, Seconds(FIRST + 60))
    view = np.array([np.sin(0.7), 0, np.cos(0.7)])
    wanted = (
        matrix(-3.5, -6.1, 1.0)
        @ matrix(0, 7.99, 0)
        @ matrix(float(yaw), float(pitch), float(roll))
        @ view
    )
    assert turned(found.attitude, view) == pytest.approx(wanted, abs=1e-9)


@pytest.mark.parametrize("name", ["yaw", "pitch", "roll"])
@pytest.mark.parametrize("angle", [0.501, -0.501, np.nan])
def test_a_mount_that_is_far_off_is_refused(name: str, angle: float) -> None:
    with pytest.raises(ValueError, match="no mount is off"):
        dataclasses.replace(RIGHT, **{name: Degrees(angle)})


@settings(deadline=None)
@given(minutes=st.integers(0, 1439))
def test_the_state_is_that_of_the_record_on_axes_that_turn_with_the_earth(minutes: int) -> None:
    moment = FIRST + 60.0 * minutes
    state = true_state(steady(LEVEL), Seconds(moment))
    place, speed = vectors(state)
    (still,) = day_states(FLIGHT, 1, np.array([moment]))
    since = (moment - dt.datetime(2000, 1, 1, 12, tzinfo=dt.UTC).timestamp()) / DAY
    turn = 2 * np.pi * (0.7790572732640 + 1.00273781191135448 * since)
    c, s = np.cos(turn), np.sin(turn)
    rough = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    assert np.linalg.norm(place) == pytest.approx(np.linalg.norm(still[:3]), abs=1e-3)
    assert np.linalg.norm(speed) == pytest.approx(np.linalg.norm(still[3:]), abs=1e-6)
    assert np.linalg.norm(place - rough @ still[:3]) < 25_000
    assert np.linalg.norm(speed - rough @ still[3:]) < 30
    assert state.valid_at == moment


def test_the_whole_period_is_replayed_and_nothing_else() -> None:
    orbit = replayed_orbit()
    for moment in (FIRST, FIRST + 100 * DAY - 0.25, LAST):
        state = true_state(orbit, Seconds(moment))
        assert np.linalg.norm(vectors(state)[0]) == pytest.approx(6.795e6, abs=3e4)
        assert abs(angles_of(state.attitude)[1]) < 12
    for moment in (FIRST - 1, LAST + 1, np.nan):
        with pytest.raises(ValueError, match="nothing is replayed"):
            true_state(orbit, Seconds(moment))
        with pytest.raises(ValueError, match="nothing is replayed"):
            experiment_state(orbit, RIGHT, Seconds(moment))


def test_the_station_flew_tail_first_on_25_march() -> None:
    moment = dt.datetime(2026, 3, 25, 1, tzinfo=dt.UTC).timestamp()
    yaw, pitch, _ = angles_of(true_state(replayed_orbit(), Seconds(moment)).attitude)
    assert abs(yaw) > 170
    assert abs(pitch) < 12


@given(days=st.integers(3, 400), begins=st.integers(0, 2 * 10**9))
def test_the_first_and_the_last_day_are_not_replayed(days: int, begins: int) -> None:
    flight = dataclasses.replace(
        FLIGHT, starts_at=Seconds(begins), states=np.zeros((days, 6)), pushes=()
    )
    first, last = replayed_period(dataclasses.replace(steady(LEVEL), flight=flight))
    assert first == begins + DAY
    assert last == begins + (days - 1) * DAY
