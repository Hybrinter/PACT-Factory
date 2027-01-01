"""Tests of the text files that hold the station's real flight."""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.bench.world.flight_records import (
    ElementSet,
    Push,
    RecordedAttitude,
    RecordedOrbit,
    read_attitude,
    read_element_sets,
    read_orbit,
    write_attitude,
    write_element_sets,
    write_orbit,
)
from pact.common.contracts.orbit import read_orbit_data
from pact.common.contracts.units import MetersPerSecond, Seconds

FIRST = "1 25544U 98067A   26091.10102623  .00008862  00000-0  17059-3 0  9992"
SECOND = "2 25544  51.6334 321.5639 0006224 257.9417 102.0874 15.48690056559805"
GAINS = st.floats(-2, 2).map(MetersPerSecond)
PUSHES = st.builds(
    Push,
    starts_at=st.integers(0, 10**9).map(lambda at: Seconds(float(at))),
    ends_at=st.integers(10**9 + 1, 2 * 10**9).map(lambda at: Seconds(float(at))),
    radial=GAINS,
    along=GAINS,
    across=GAINS,
)
ORBIT = """seed,7
sunlight,0.0035000
start,86400
day,1.0000,2.0000,3.0000,4.0000000,5.0000000,6.0000000,0.0100000,0.0200000,0.0300000,0.0040000
push,90000,90060,0.100000,-0.200000,0.300000
"""


@given(
    seed=st.integers(0, 10**8),
    days=st.lists(st.lists(st.floats(-7e6, 7e6), min_size=10, max_size=10), min_size=1, max_size=3),
    pushes=st.lists(PUSHES, max_size=2),
)
def test_an_orbit_is_read_as_it_was_written(
    seed: int, days: list[list[float]], pushes: list[Push]
) -> None:
    rows = np.array(days)
    orbit = RecordedOrbit(
        seed=seed,
        sunlight=0.0123456,
        starts_at=Seconds(86400.0),
        states=rows[:, :6],
        drag=rows[:, 6:],
        pushes=tuple(pushes),
    )
    found = read_orbit(write_orbit(orbit))
    assert (found.seed, found.sunlight, found.starts_at) == (seed, 0.0123456, 86400)
    assert np.abs(found.states[:, :3] - orbit.states[:, :3]).max() <= 6e-5
    assert np.abs(found.states[:, 3:] - orbit.states[:, 3:]).max() <= 6e-8
    assert np.abs(found.drag - orbit.drag).max() <= 6e-8
    for mine, given_push in zip(found.pushes, pushes, strict=True):
        assert (mine.starts_at, mine.ends_at) == (given_push.starts_at, given_push.ends_at)
        for name in ("radial", "along", "across"):
            assert getattr(mine, name) == pytest.approx(getattr(given_push, name), abs=6e-7)
    assert write_orbit(found) == write_orbit(read_orbit(write_orbit(found)))


def test_the_lines_of_an_orbit_mean_what_they_say() -> None:
    orbit = read_orbit(ORBIT)
    assert orbit.states.tolist() == [[1, 2, 3, 4, 5, 6]]
    assert orbit.drag.tolist() == [[0.01, 0.02, 0.03, 0.004]]
    (push,) = orbit.pushes
    assert (push.starts_at, push.ends_at) == (90000, 90060)
    assert (push.radial, push.along, push.across) == (0.1, -0.2, 0.3)
    assert write_orbit(orbit) == ORBIT


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("seed,7\n", ""),
        ("seed,7", "seed,7\nseed,8"),
        ("sunlight,0.0035000", "sunlight,bright"),
        ("start", "begin"),
        (",0.0040000", ""),
        ("day,1", "day,one"),
        ("push,90000,", "push,"),
    ],
)
def test_a_damaged_orbit_is_refused(old: str, new: str) -> None:
    with pytest.raises(ValueError, match=r".+"):
        read_orbit(ORBIT.replace(old, new))


def test_an_orbit_without_days_is_refused() -> None:
    with pytest.raises(ValueError, match="four drag factors"):
        read_orbit("seed,7\nsunlight,0.0035\nstart,86400\n")


@given(
    steps=st.lists(st.integers(1, 10**6), min_size=1, max_size=5),
    angle=st.floats(-math.pi, math.pi),
    is_unseen=st.booleans(),
)
def test_an_attitude_is_read_as_it_was_written(
    steps: list[int], angle: float, *, is_unseen: bool
) -> None:
    count = len(steps)
    turn = [math.cos(angle), 0.6 * math.sin(angle), 0, -0.8 * math.sin(angle)]
    attitude = RecordedAttitude(
        moments=1.77e9 + np.cumsum(steps) / 1000,
        turns=np.tile(turn, (count, 1)),
        is_unseen=np.array([is_unseen] * count),
    )
    found = read_attitude(write_attitude(attitude))
    assert np.abs(found.moments - attitude.moments).max() < 1e-6
    assert np.abs(found.turns - attitude.turns).max() <= 6e-9
    assert np.abs(np.linalg.norm(found.turns, axis=1) - 1).max() < 1e-7
    assert found.is_unseen.tolist() == [is_unseen] * count


@pytest.mark.parametrize("text", ["", "1,1,0,0,0\n", "1,1,0,0,0,0\n1,1,0,0,0,0\n", "1,1,0,0,x,0\n"])
def test_a_damaged_attitude_is_refused(text: str) -> None:
    with pytest.raises(ValueError, match=r".+"):
        read_attitude(text)


@given(created=st.lists(st.integers(0, 2 * 10**9), max_size=4), number=st.integers(0, 10**10))
def test_element_sets_are_read_as_they_were_written(created: list[int], number: int) -> None:
    orbit = read_orbit_data(f"{FIRST}\n{SECOND}")
    sets = tuple(
        ElementSet(created_at=Seconds(float(at)), number=number, orbit=orbit) for at in created
    )
    text = write_element_sets(sets)
    assert text.splitlines() == [f"{at},{number},{FIRST},{SECOND}" for at in created]
    if created == sorted(created):
        assert read_element_sets(text) == sets
    else:
        with pytest.raises(ValueError, match="not in the order"):
            read_element_sets(text)
