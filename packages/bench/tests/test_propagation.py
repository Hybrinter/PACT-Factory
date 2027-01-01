"""Tests of the station's flight, against what NASA and MAXI said and the fit never saw."""

import dataclasses
from importlib import resources
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import satkit
import satkit_data
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.world.flight_records import (
    Push,
    RecordedOrbit,
    read_attitude,
    read_element_sets,
    read_orbit,
)
from pact.bench.world.propagation import day_states, flight_settings
from pact.common.contracts.units import MetersPerSecond, Seconds

DAY = 86400.0
RECORDS = resources.files("pact.bench.world") / "records"
ORBIT = read_orbit((RECORDS / "orbit.csv").read_text(encoding="utf-8"))
POSITIONS = [
    line.split(",")
    for line in Path(__file__).with_name("positions.csv").read_text(encoding="utf-8").splitlines()
]
QUIET_DAY = 5


def begin_of(day: int) -> float:
    return float(ORBIT.starts_at) + day * DAY


def distances(day: int, source: str) -> NDArray[np.float64]:
    """Compare one day with the positions of one source."""
    begin = begin_of(day)
    rows = [
        [float(number) for number in numbers]
        for name, *numbers in POSITIONS
        if name == source and begin <= float(numbers[0]) < begin + DAY
    ]
    if not rows:
        return np.zeros(0)
    found = np.array(rows)
    return np.linalg.norm(day_states(ORBIT, day, found[:, 0])[:, :3] - found[:, 1:], axis=1)


@pytest.mark.parametrize("day", [0, 1, 19, 41, 53, 75, 130, 151, 181])
def test_the_flight_joins_and_agrees_with_measured_positions(day: int) -> None:
    (end,) = day_states(ORBIT, day, np.array([begin_of(day + 1)]))
    assert np.linalg.norm(end[:3] - ORBIT.states[day + 1, :3]) < 0.5
    assert np.linalg.norm(end[3:] - ORBIT.states[day + 1, 3:]) < 5e-4
    maxi = distances(day, "maxi")
    assert len(maxi) > 5 or day in {0, 181}
    assert (maxi < 500).all()
    assert (distances(day, "nasa") < 1000).all()


@settings(deadline=None)
@given(share=st.floats(0, 1))
def test_a_day_is_flown_smoothly(share: float) -> None:
    at = begin_of(QUIET_DAY) + share * (DAY - 2)
    before, now, after = day_states(ORBIT, QUIET_DAY, np.array([at, at + 1, at + 2]))
    assert (after[:3] - before[:3]) / 2 == pytest.approx(now[3:], abs=0.01)
    assert np.linalg.norm(now[:3]) == pytest.approx(6.795e6, abs=2e4)
    pull = -3.986e14 * now[:3] / np.linalg.norm(now[:3]) ** 3
    assert (after[3:] - before[3:]) / 2 == pytest.approx(pull, abs=0.03)


def test_a_day_begins_as_recorded() -> None:
    found = day_states(ORBIT, QUIET_DAY, np.array([begin_of(QUIET_DAY)]))
    assert found[0] == pytest.approx(ORBIT.states[QUIET_DAY], abs=1e-6)


def test_a_push_makes_the_station_faster_and_drag_slows_it() -> None:
    begin = begin_of(QUIET_DAY)
    gains = (0.3, 2.0, -0.7)
    radial, along, across = (MetersPerSecond(gain) for gain in gains)
    push = Push(
        starts_at=Seconds(begin + 1000),
        ends_at=Seconds(begin + 1010),
        radial=radial,
        along=along,
        across=across,
    )
    calm = dataclasses.replace(ORBIT, pushes=())
    pushed = dataclasses.replace(ORBIT, pushes=(push,))
    moments = begin + np.array([1000.0, 1010, 43200, 64800, 80000])
    without, with_push = (day_states(orbit, QUIET_DAY, moments) for orbit in (calm, pushed))
    assert with_push[0] == pytest.approx(without[0], abs=1e-3)
    up = without[1, :3] / np.linalg.norm(without[1, :3])
    side = np.cross(without[1, :3], without[1, 3:])
    side /= np.linalg.norm(side)
    axes = np.array([up, np.cross(side, up), side])
    assert axes @ (with_push[1] - without[1])[3:] == pytest.approx(gains, abs=0.03)
    drag = ORBIT.drag.copy()
    drag[QUIET_DAY, 3] += 0.01
    slowed = day_states(dataclasses.replace(calm, drag=drag), QUIET_DAY, moments)
    assert slowed[:4] == pytest.approx(without[:4], abs=0.2)
    ahead = without[4, 3:] / np.linalg.norm(without[4, 3:])
    assert 20 < ahead @ (slowed[4] - without[4])[:3] < 500
    lit = day_states(dataclasses.replace(calm, sunlight=0.02), QUIET_DAY, moments)
    assert np.linalg.norm((lit - without)[4, :3]) > 1


@given(day=st.integers(-3, 400).filter(lambda day: not 0 <= day < 183))
def test_days_that_are_not_recorded_are_refused(day: int) -> None:
    with pytest.raises(ValueError, match="not one of the 183"):
        day_states(ORBIT, day, np.array([begin_of(day)]))


@pytest.mark.parametrize("into", [-1.0, DAY + 1, np.nan])
def test_moments_outside_the_day_are_refused(into: float) -> None:
    with pytest.raises(ValueError, match="not all moments"):
        day_states(ORBIT, 5, np.array([begin_of(5), begin_of(5) + into]))


def test_satkit_uses_what_was_observed_and_no_network() -> None:
    flight_settings.cache_clear()
    settings = flight_settings()
    assert (settings.gravity_degree, settings.abs_error, settings.rel_error) == (36, 1e-5, 1e-11)
    storm = satkit.spaceweather.get(satkit.time(2025, 12, 3))
    assert storm["ap_avg"] == 31
    assert satkit.utils.is_offline()
    with pytest.raises(RuntimeError, match=r"(?i)offline"):
        satkit.utils.update_datafiles()


def test_satkit_is_told_all_this_by_us(monkeypatch: pytest.MonkeyPatch) -> None:
    offline, folder, earth, weather = Mock(), Mock(), Mock(), Mock()
    monkeypatch.setattr(satkit.utils, "set_offline", offline)
    monkeypatch.setattr(satkit.utils, "set_datadir", folder)
    monkeypatch.setattr(satkit.eop, "init_from_bytes", earth)
    monkeypatch.setattr(satkit.spaceweather, "init_from_bytes", weather)
    flight_settings.cache_clear()
    flight_settings()
    offline.assert_called_once_with(enabled=True)
    folder.assert_called_once_with(Path(satkit_data.__file__).parent / "data")
    earth.assert_called_once_with((RECORDS / "earth_orientation.txt").read_bytes())
    weather.assert_called_once_with((RECORDS / "space_weather.csv").read_bytes())


def test_the_records_cover_the_period() -> None:
    assert ORBIT.starts_at == 1769817600
    assert len(ORBIT.states) == 183
    assert len(ORBIT.pushes) == 14
    assert isinstance(ORBIT, RecordedOrbit)
    attitude = read_attitude((RECORDS / "attitude.csv").read_text(encoding="utf-8"))
    assert attitude.moments[0] < 1769904000 + 60
    assert attitude.moments[-1] > 1785542400 - 60
    assert np.linalg.norm(attitude.turns, axis=1) == pytest.approx(1, abs=1e-7)
    sets = read_element_sets((RECORDS / "elements.csv").read_text(encoding="utf-8"))
    assert len(sets) == 842
    assert float(sets[0].created_at) < 1769904000 - 14 * DAY
