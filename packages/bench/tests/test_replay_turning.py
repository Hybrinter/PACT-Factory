"""Tests of the station's recorded attitude, and of how it is made."""

from unittest.mock import patch

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.replay.samples import Samples, between_samples, misses, one_by_one, orbit_axes
from pact.bench.replay.turning import relative_turns, thin_out, turn_moments, yaw_of
from pact.bench.world import attitude
from pact.bench.world.attitude import needed_points, recorded_turns, turned_between
from pact.bench.world.flight_records import RecordedAttitude
from pact.common.contracts.units import Degrees

ANGLES = st.floats(-3, 3)
RADIUS, RATE = 6.8e6, 1.13e-3


def matrix(turn: NDArray[np.float64]) -> NDArray[np.float64]:
    """Write a quaternion as a matrix, in a way of its own."""
    w, x, y, z = turn
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + 2 * w * cross + 2 * cross @ cross


def about(axis: int, angle: float) -> NDArray[np.float64]:
    turn = np.zeros(4)
    turn[0], turn[1 + axis] = np.cos(angle / 2), np.sin(angle / 2)
    return turn


def turned(yaw: float, pitch: float, roll: float) -> NDArray[np.float64]:
    """Turn about z, then the new y, then the new x."""
    found = np.array([1.0, 0, 0, 0])
    for axis, angle in ((2, yaw), (1, pitch), (0, roll)):
        (a, *u), (b, *v) = found, about(axis, angle)
        found = np.array(
            [a * b - np.dot(u, v), *(np.cross(u, v) + a * np.array(v) + b * np.array(u))]
        )
    return found


def circle(moments: NDArray[np.float64], tilt: float) -> NDArray[np.float64]:
    """Fly along a circle in a tilted plane."""
    first, second = np.array([1.0, 0, 0]), np.array([0, np.cos(tilt), np.sin(tilt)])
    phase = (RATE * moments)[:, None]
    places = RADIUS * (np.cos(phase) * first + np.sin(phase) * second)
    speeds = RADIUS * RATE * (np.cos(phase) * second - np.sin(phase) * first)
    return np.hstack([places, speeds])


@given(numbers=st.lists(st.integers(), max_size=5))
def test_tasks_are_worked_on_in_order(numbers: list[int]) -> None:
    assert one_by_one(lambda number: number + 1, numbers) == [number + 1 for number in numbers]


@given(moment=st.floats(0, 6000), tilt=ANGLES)
def test_the_axes_of_the_orbit_point_up_forward_and_across(moment: float, tilt: float) -> None:
    (state,) = circle(np.array([moment]), tilt)
    ((up, along, across),) = orbit_axes(state[None])
    assert up == pytest.approx(state[:3] / RADIUS, abs=1e-12)
    assert along == pytest.approx(state[3:] / RADIUS / RATE, abs=1e-12)
    assert across == pytest.approx([0, -np.sin(tilt), np.cos(tilt)], abs=1e-12)


@given(
    moment=st.floats(0, 6000),
    up=st.floats(-1e4, 1e4),
    along=st.floats(-1e6, 1e6),
    across=st.floats(-1e4, 1e4),
)
def test_misses_follow_the_curved_track(
    moment: float, up: float, along: float, across: float
) -> None:
    state = circle(np.array([moment]), 0.9)
    ((radial, forward, sideways),) = orbit_axes(state)
    level = np.cos(along / RADIUS) * radial + np.sin(along / RADIUS) * forward
    tilt = across / RADIUS
    point = (RADIUS + up) * (np.cos(tilt) * level + np.sin(tilt) * sideways)
    with_speed = np.append(point, [moment, up, along])
    assert misses(state, with_speed[None])[0] == pytest.approx([up, along, across], abs=1e-3)


@given(share=st.floats(0, 1), start=st.floats(0, 6000))
def test_a_minute_between_samples_is_filled_in(share: float, start: float) -> None:
    moments = start + np.array([0.0, 60, 110, 170])
    samples = Samples(moments=moments, states=circle(moments, 0.9))
    wanted = start + np.array([60 * share, 110 + 60 * share, 170 * share])
    found = between_samples(samples, wanted)
    assert np.abs(found - circle(wanted, 0.9))[:, :3].max() < 0.7
    assert np.abs(found - circle(wanted, 0.9))[:, 3:].max() < 0.05
    assert between_samples(samples, moments) == pytest.approx(samples.states, abs=1e-6)


@given(yaw=ANGLES, pitch=st.floats(-1.5, 1.5), roll=ANGLES, moment=st.floats(0, 6000))
def test_attitude_is_told_against_level_axes(
    yaw: float, pitch: float, roll: float, moment: float
) -> None:
    turns = turned(yaw, pitch, roll)[None]
    states = circle(np.array([moment]), 0.9)
    ((up, along, across),) = orbit_axes(states)
    level = np.column_stack([along, -across, -up])
    found = relative_turns(turns, states)
    assert level @ matrix(found[0]) == pytest.approx(matrix(turns[0]), abs=1e-9)
    assert yaw_of(turns)[0] == pytest.approx(yaw, abs=1e-6)


@given(start=ANGLES, turn=st.floats(-3, 3), share=st.floats(0, 1), sign=st.sampled_from([1, -1]))
def test_turning_is_even_and_takes_the_shorter_way(
    start: float, turn: float, share: float, sign: int
) -> None:
    first, second = about(2, start), sign * about(2, start + turn)
    found = turned_between(first[None], second[None], np.array([share]))[0]
    assert matrix(found) == pytest.approx(matrix(about(2, start + share * turn)), abs=1e-5)
    assert np.linalg.norm(found) == pytest.approx(1, abs=1e-12)


@given(share=st.floats(0, 1))
def test_the_nearest_record_holds_outside(share: float) -> None:
    record = RecordedAttitude(
        moments=np.array([10.0, 20, 40]),
        turns=np.array([about(1, 0.0), about(1, 0.4), about(1, 1.0)]),
        is_unseen=np.zeros(3, dtype=np.bool_),
    )
    moments = np.array([9 * share, 10 + 10 * share, 20 + 20 * share, 41 + share])
    expected = [0, 0.4 * share, 0.4 + 0.6 * share, 1]
    found = recorded_turns(record, moments)
    assert found == pytest.approx(np.array([about(1, a) for a in expected]), abs=1e-5)
    alone = RecordedAttitude(
        moments=record.moments[:1], turns=record.turns[:1], is_unseen=record.is_unseen[:1]
    )
    assert recorded_turns(alone, moments) == pytest.approx(np.tile(about(1, 0.0), (4, 1)))


@given(begin=st.integers(11, 30), length=st.integers(12, 40), late=st.floats(0, 0.9))
def test_a_turn_is_found_where_the_yaw_passes_45_degrees(
    begin: int, length: int, late: float
) -> None:
    moments = np.array([60 * n + late for n in range(100)])
    is_away = (moments >= 60 * begin) & (moments < 60 * (begin + length))
    turns = np.array([about(2, 3.0 if away else -0.5) for away in is_away])
    assert turn_moments(moments, turns) == [60 * (begin - 1), 60 * (begin + length - 1)]


def test_crossings_within_ten_minutes_are_one_turn() -> None:
    moments = np.array([60.0 * n for n in range(40)])
    turns = np.array([about(2, 1.0 if 5 <= n < 9 or n >= 30 else 0.5) for n in range(40)])
    assert turn_moments(moments, turns) == [60 * (4 + 8) / 2, 60 * 29]
    assert turn_moments(moments, np.tile(about(2, 0.7), (40, 1))) == []


@given(rate=st.floats(-1e-4, 1e-4), swing=st.floats(0, 0.3), gap=st.integers(0, 300))
def test_few_points_are_enough(rate: float, swing: float, gap: int) -> None:
    moments = np.concatenate([np.arange(400.0), 400.0 + gap + np.arange(300)])
    angles = rate * moments + swing * np.sin(moments / 100)
    turns = np.array([about(1, angle) for angle in angles])
    turns[::7] *= -1
    kept = thin_out(moments, turns)
    signs = np.sign(np.einsum("ij,ij->i", recorded_turns(kept, moments), turns))[:, None]
    errors = np.linalg.norm(recorded_turns(kept, moments) * signs - turns, axis=1)
    assert np.degrees(2 * errors.max()) <= 0.0201
    assert {0.0, moments[-1]} <= set(kept.moments)
    assert len(kept.moments) <= 110
    assert kept.moments[kept.is_unseen].tolist() == ([399.0] if gap > 4 else [])
    if gap > 4:
        assert 400.0 + gap in kept.moments


@given(tolerance=st.floats(0.05, 5), forced=st.integers(0, 299))
def test_a_wider_tolerance_needs_fewer_points(tolerance: float, forced: int) -> None:
    moments = np.arange(300.0)
    turns = np.array([about(2, np.sin(moment / 30)) for moment in moments])
    record = RecordedAttitude(moments=moments, turns=turns, is_unseen=np.zeros(300, dtype=np.bool_))
    is_forced = moments == forced
    needed = needed_points(record, is_forced, Degrees(tolerance))
    assert needed[[0, forced, -1]].all()
    assert is_forced.sum() == 1
    few = RecordedAttitude(
        moments=moments[needed], turns=turns[needed], is_unseen=record.is_unseen[needed]
    )
    errors = 2 * np.linalg.norm(recorded_turns(few, moments) - turns, axis=1)
    assert np.degrees(errors.max()) <= tolerance
    assert needed.sum() <= 10 + 60 / np.sqrt(tolerance)


def test_steady_flight_needs_two_points() -> None:
    """One round settles it. Going on would find the same, but only after a round for each point."""
    with patch.object(attitude, "recorded_turns", wraps=recorded_turns) as rounds:
        kept = thin_out(np.arange(100.0), np.tile(about(1, 0.3), (100, 1)))
    assert kept.moments.tolist() == [0, 99]
    rounds.assert_called_once()


def test_points_that_cannot_be_kept_are_refused() -> None:
    with pytest.raises(ValueError, match="no attitude"):
        thin_out(np.zeros(0), np.zeros((0, 4)))
    with pytest.raises(RuntimeError, match="no unit quaternion"):
        thin_out(np.arange(300.0), np.random.default_rng(1).normal(size=(300, 4)) * 9)
