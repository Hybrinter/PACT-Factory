"""Tests of the simulated orbit, against where NASA says that the station was.

`nasa_positions.csv` holds the first position of the files that NASA's flight control published from
February to July 2026, with the inertial velocity. On 10 June it is the eleventh, because the first
ten leave out a reboost. `astropy` turned them to the axes of the Earth, so that `satkit` does not
check itself. They are in m and m/s, at moments in UTC.
"""

import csv
import math
from pathlib import Path

import numpy as np
import pytest
import satkit
import satkit_data
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.world import attitude
from pact.bench.world.attitude import true_attitude
from pact.bench.world.orbit import TrueOrbit, _flight, fly, true_state
from pact.common.contracts.orbit import StationState
from pact.common.contracts.units import Seconds

FEBRUARY = Seconds(1769904000.0)
AUGUST = Seconds(1785542400.0)
MINUTE = Seconds(60.0)
JULY_REBOOST = Seconds(1782938940.0)
MARCH_TURN = Seconds(1774360200.0)
EARTH_RATE = 7.292115e-5

type Vector = NDArray[np.float64]


def nasa_positions() -> list[tuple[float, ...]]:
    with Path(__file__).with_name("nasa_positions.csv").open(encoding="utf-8") as file:
        return [tuple(map(float, row)) for row in list(csv.reader(file))[1:]]


@pytest.fixture(scope="module")
def around_the_reboost() -> TrueOrbit:
    return fly(JULY_REBOOST - Seconds(1000.0), JULY_REBOOST + Seconds(5000.0))


@pytest.fixture(scope="module")
def turning_around() -> TrueOrbit:
    return fly(MARCH_TURN - MINUTE, MARCH_TURN + MINUTE)


def place(state: StationState) -> Vector:
    return np.array([float(state.position.x), float(state.position.y), float(state.position.z)])


def motion(state: StationState) -> Vector:
    return np.array([float(state.velocity.x), float(state.velocity.y), float(state.velocity.z)])


@given(after=st.floats(0, 5990))
def test_the_velocity_leaves_out_the_turning_of_the_earth(
    around_the_reboost: TrueOrbit, after: float
) -> None:
    orbit = around_the_reboost
    first = orbit.states[0].valid_at + Seconds(after)
    states = [true_state(orbit, first + Seconds(later)) for later in (0.0, 0.5, 1.0)]
    over_ground = place(states[2]) - place(states[0])
    x, y, _ = place(states[1])
    turning = EARTH_RATE * np.array([-y, x, 0])
    assert motion(states[1]) == pytest.approx(over_ground + turning, abs=0.01)


@pytest.mark.parametrize("after", [15, 985, 1015, 1300, 1558, 1567, 1583, 3000, 5985])
def test_between_two_steps_the_orbit_is_as_if_computed(
    around_the_reboost: TrueOrbit, after: float
) -> None:
    moment = around_the_reboost.states[0].valid_at + Seconds(after)
    state = true_state(around_the_reboost, moment)
    computed = fly(moment - MINUTE, moment).states[-1]
    assert place(state) == pytest.approx(place(computed), abs=0.05)
    assert motion(state) == pytest.approx(motion(computed), abs=0.01)


@given(after=st.floats(0, 120))
def test_the_experiment_turns_as_recorded_between_two_steps(
    turning_around: TrueOrbit, after: float
) -> None:
    orbit = turning_around
    moment = orbit.states[0].valid_at + Seconds(after)
    assert true_state(orbit, moment).attitude == true_attitude(moment)


def test_the_flight_uses_its_own_tables_only(tmp_path: Path) -> None:
    fly(FEBRUARY, FEBRUARY + MINUTE)
    weather, orientation = satkit.spaceweather.coverage(), satkit.eop.coverage()
    flown = Path(attitude.__file__).with_name("flown")
    for table, name in ((satkit.eop, "earth_orientation"), (satkit.spaceweather, "weather")):
        lines = (flown / f"{name}.txt").read_bytes().splitlines(keepends=True)
        table.init_from_bytes(b"".join(lines[:100]))
    satkit.utils.set_datadir(str(tmp_path))
    satkit.utils.set_offline(False)
    _flight.cache_clear()
    fly(FEBRUARY, FEBRUARY + MINUTE)
    assert (satkit.spaceweather.coverage(), satkit.eop.coverage()) == (weather, orientation)
    assert satkit.utils.is_offline()
    assert satkit.utils.datadir() == str(Path(satkit_data.__file__).with_name("data"))


def test_a_minute_of_flight_has_three_states_along_its_way() -> None:
    starts_at = Seconds(nasa_positions()[-2][0])
    states = fly(starts_at, starts_at + MINUTE).states
    assert [float(state.valid_at - starts_at) for state in states] == [0, 30, 60]
    way = [np.linalg.norm(place(state) - place(states[0])) for state in states]
    assert way == pytest.approx([0, 220e3, 440e3], abs=10e3)


def test_the_orbit_covers_the_mission_in_short_steps(around_the_reboost: TrueOrbit) -> None:
    orbit = around_the_reboost
    moments = [float(state.valid_at) for state in orbit.states]
    assert moments[0] == float(JULY_REBOOST) - 1000
    assert moments[-1] == float(JULY_REBOOST) + 5000
    assert 0 < np.diff(moments).min() <= np.diff(moments).max() <= 30


@pytest.mark.parametrize(
    ("starts_at", "ends_at"),
    [
        (FEBRUARY - Seconds(1.0), FEBRUARY + MINUTE),
        (AUGUST - MINUTE, AUGUST + Seconds(1.0)),
        (FEBRUARY, FEBRUARY),
        (AUGUST, FEBRUARY),
        (FEBRUARY, FEBRUARY + Seconds(0.99)),
        (Seconds(math.nan), AUGUST),
        (FEBRUARY, Seconds(math.nan)),
    ],
)
def test_a_mission_outside_the_recorded_months_is_refused(
    starts_at: Seconds, ends_at: Seconds
) -> None:
    with pytest.raises(ValueError, match="no flight"):
        fly(starts_at, ends_at)


@pytest.mark.parametrize("apart", [0.5, 1e-3, 1e-6, 3e-7])
def test_a_mission_can_start_just_before_a_change_or_end_just_after_it(apart: float) -> None:
    change = Seconds(nasa_positions()[1][0])
    begun = fly(change - Seconds(apart), change + MINUTE).states
    ended = fly(change - MINUTE, change + Seconds(apart)).states
    for states in (begun, ended):
        moments = np.array([float(state.valid_at) for state in states])
        assert np.all((np.diff(moments) > 0.999) & (np.diff(moments) < 31))
        assert float(moments[-1] - moments[0]) == pytest.approx(60 + apart, abs=1e-6)


@pytest.mark.parametrize("after", [-0.1, 6000.1, math.nan])
def test_nothing_is_known_outside_the_mission(around_the_reboost: TrueOrbit, after: float) -> None:
    orbit = around_the_reboost
    with pytest.raises(ValueError, match="does not fly"):
        true_state(orbit, orbit.states[0].valid_at + Seconds(after))


@settings(deadline=None, max_examples=50)
@given(
    flown=st.sampled_from(nasa_positions()[:-1]),
    later=st.floats(0, 2000).map(Seconds),
    duration=st.floats(1, 2000).map(Seconds),
)
def test_a_mission_can_start_and_end_at_any_moment(
    flown: tuple[float, ...], later: Seconds, duration: Seconds
) -> None:
    starts_at = Seconds(flown[0]) + later
    orbit = fly(starts_at, starts_at + duration)
    moments = np.array([float(state.valid_at) for state in orbit.states])
    assert (moments[0], moments[-1]) == (float(starts_at), float(starts_at + duration))
    assert np.all((np.diff(moments) > 0.999) & (np.diff(moments) < 31))
    for state in orbit.states:
        assert np.linalg.norm(place(state)) == pytest.approx(6.79e6, abs=3e4)
        assert np.linalg.norm(motion(state)) == pytest.approx(7665, abs=30)
        assert state.attitude == true_attitude(state.valid_at)


@pytest.mark.parametrize("row", nasa_positions(), ids=lambda row: f"{row[0]:.0f}")
def test_the_station_flies_without_jumps_to_where_nasa_saw_it(row: tuple[float, ...]) -> None:
    moment = Seconds(row[0])
    state = fly(max(moment - MINUTE, FEBRUARY), moment).states[-1]
    position, velocity = np.array(row[1:4]), np.array(row[4:])
    up = position / np.linalg.norm(position)
    port = np.cross(position, velocity) / np.linalg.norm(np.cross(position, velocity))
    miss = place(state) - position
    assert abs(np.linalg.norm(place(state)) - np.linalg.norm(position)) < 100
    assert abs(miss @ port) < 110
    assert abs(miss @ np.cross(port, up)) < 2400
    assert np.linalg.norm(motion(state) - velocity) < 3
    onwards = fly(moment, moment + MINUTE).states[0]
    assert np.linalg.norm(place(onwards) - place(state)) < 0.02
    assert np.linalg.norm(motion(onwards) - motion(state)) < 1e-4


def test_a_long_mission_stays_on_the_same_flight_as_a_short_one() -> None:
    starts_at, ends_at = (Seconds(nasa_positions()[row][0]) + MINUTE for row in (14, 16))
    long, short = fly(starts_at, ends_at).states[-1], fly(ends_at - MINUTE, ends_at).states[-1]
    assert np.linalg.norm(place(long) - place(short)) < 0.1
