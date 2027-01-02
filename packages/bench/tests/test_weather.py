"""Tests of weather records, and of how ERA5 becomes one."""

import math
from functools import partial
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numcodecs import Blosc
from numpy.typing import NDArray

from pact.bench.scenery import weather as weather_module
from pact.bench.scenery.weather import PRESSURES, PROFILES, era5_numbers, weather_texts
from pact.bench.world.rise import WARMTH
from pact.bench.world.weather import GRAVITY, air_column, most_vapor, read_weather
from pact.common.contracts.units import Meters, Seconds

NAMES = "moment,ceiling,height,pressure,temperature,vapor,east,north,gust,lift,eddy"
MIDNIGHT = 1_767_225_600

LAND = Path(__file__).parent / "land"

type Values = NDArray[np.float64]


@given(st.lists(st.floats(-100, 100), min_size=10, max_size=10), st.floats(0, 1), st.integers(1, 9))
def test_weather_changes_evenly_between_hours(
    numbers: list[float], share: float, hours: int
) -> None:
    """A record comes back from its text, and the numbers between two moments lie between theirs."""
    numbers[2], numbers[3] = 50_000 + numbers[2], 200 + abs(numbers[3])
    rows = [
        [0, *numbers],
        [0, *(2 * one for one in numbers)],
        [3600 * hours, *(one + 1 for one in numbers)],
        [3600 * hours, *(2 * one + 1 for one in numbers)],
    ]
    text = "\n".join([NAMES, *(",".join(map(repr, row)) for row in rows), ""])
    record = read_weather(text)
    found = air_column(record, Seconds(share * 3600 * hours), Meters(numbers[1] + share))
    arrays = (
        found.heights,
        found.pressures,
        found.temperatures,
        found.vapors,
        found.easts,
        found.norths,
        found.gusts,
        found.lifts,
        found.eddies,
    )
    assert float(found.ceiling) == pytest.approx(numbers[0] + share, abs=1e-9)
    for known, one in zip(arrays, numbers[1:], strict=True):
        expected = np.array([one + share, 2 * one + share])
        if known is found.vapors:
            expected = np.minimum(expected, most_vapor(found.temperatures, found.pressures))
        assert known == pytest.approx(expected, abs=1e-9)
    for outside in (-1.0, 3600 * hours + 1.0):
        with pytest.raises(ValueError, match="the weather is known from"):
            air_column(record, Seconds(outside), Meters(numbers[1]))
    with pytest.raises(ValueError, match="reshape"):
        read_weather("\n".join([NAMES, *(",".join(map(repr, row)) for row in rows[:-1])]))


@given(st.floats(-2900, 2900), st.floats(0, 1), st.sampled_from(["summer", "winter"]))
def test_air_follows_the_real_ground(shift: float, share: float, season: str) -> None:
    """The wind stays, and the vapor that it can hold. High up, nothing changes."""
    record = read_weather((LAND / f"{season}.csv").read_text(encoding="utf-8"))
    first, last = record.moments
    moment, smooth = Seconds(float(first + share * (last - first))), float(record.numbers[0, 0, 1])
    flat, moved = (air_column(record, moment, Meters(smooth + one)) for one in (0, shift))
    assert moved.heights[0] == pytest.approx(smooth + shift)
    assert (np.diff(moved.heights) > 0).all()
    high = flat.heights > smooth + 5000
    assert moved.heights[high] == pytest.approx(flat.heights[high])
    assert moved.temperatures[high] == pytest.approx(flat.temperatures[high])
    left = 1 - (float(flat.ceiling) - smooth) / 5000
    assert float(moved.ceiling) == pytest.approx(float(flat.ceiling) + shift * left)
    assert np.array_equal(moved.easts, flat.easts)
    held = most_vapor(moved.temperatures, moved.pressures)
    assert (moved.vapors <= held).all()
    assert np.array_equal(moved.vapors[moved.vapors < held], flat.vapors[moved.vapors < held])
    assert (moved.vapors <= flat.vapors).all()
    first_warmth, second_warmth = (
        air.temperatures * (100_000 / air.pressures) ** (2 / 7) for air in (flat, moved)
    )
    assert second_warmth == pytest.approx(first_warmth, rel=1e-6)
    weight = -np.diff(np.log(moved.pressures)) * 287.05 / 9.80665
    thick = np.diff(moved.heights) / (moved.temperatures[1:] + moved.temperatures[:-1]) * 2
    assert weight.sum() == pytest.approx(thick.sum(), rel=0.04)


@given(st.floats(3001, 9000), st.sampled_from([-1, 1]))
def test_ground_far_from_that_of_the_weather_is_refused(away: float, side: int) -> None:
    """Then the record belongs to another place."""
    record = read_weather((LAND / "summer.csv").read_text(encoding="utf-8"))
    ground = float(record.numbers[0, 0, 1]) + side * away
    with pytest.raises(ValueError, match="away from that of the weather"):
        air_column(record, Seconds(float(record.moments[0])), Meters(ground))


def coarse_world(north: float, east: float) -> Values:
    """Make a world with a point every 10 degrees that changes evenly from place to place."""
    latitudes, longitudes = np.linspace(90, -90, 19), np.arange(0, 360, 10.0)
    return north * latitudes[:, None] + east * np.cos(np.radians(longitudes))


@given(
    st.lists(st.tuples(st.floats(-90, 90), st.floats(-180, 360)), min_size=1, max_size=4),
    st.tuples(st.floats(-3, 3), st.floats(-3, 3)),
    st.integers(-5000, 5000),
    st.sampled_from(["temperature", "surface_pressure"]),
)
def test_numbers_are_blended_between_points(
    places: list[tuple[float, float]], slopes: tuple[float, float], hour: int, name: str
) -> None:
    """The last point to the east is next to the first one. Each hour has a file of its own."""
    levels = 37 if name in PROFILES else 1
    asked = []

    def load(address: str) -> bytes:
        asked.append(address)
        world = np.arange(levels)[:, None, None] + coarse_world(*slopes)
        return bytes(Blosc().encode(world.astype("<f4")))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(weather_module, "GRID", (19, 36))
        moment = Seconds(MIDNIGHT + 3600 * hour)
        found = era5_numbers(name, moment, np.array(places), load)
        with pytest.raises(ValueError, match="only full hours"):
            era5_numbers(name, Seconds(float(moment) + 60), np.array(places), load)
    nodes = np.cos(np.radians(np.arange(0, 361, 10.0)))
    for one, (latitude, longitude) in enumerate(places):
        bend = np.interp(longitude % 360, np.arange(0, 361, 10.0), nodes)
        expected = slopes[0] * latitude + slopes[1] * bend
        assert found[:, one] == pytest.approx(np.arange(levels) + expected, abs=1e-3)
    file = f"{name}/{1_104_504 + hour}.0.0" + (".0" if levels > 1 else "")
    assert [address.split(".zarr-v3/")[1] for address in asked] == [file]


@given(st.integers(0, 9), st.sampled_from(["no network", "no such file"]))
def test_a_missing_hour_is_reported(hour: int, reason: str) -> None:
    """Nothing is made up for it."""
    place, moment = np.array([[50.0, 7]]), Seconds(MIDNIGHT + 3600 * hour)
    load = Mock(side_effect=OSError(reason))
    with pytest.raises(OSError, match=reason):
        era5_numbers("temperature", moment, place, load)
    with pytest.raises(OSError, match=reason):
        weather_texts((moment,), place, np.zeros(1), load)
    with pytest.raises(ValueError, match="only full hours"):
        weather_texts((Seconds(float(moment) + 1),), place, np.zeros(1), load)


def era5(surface: dict[str, float], lapse: float, address: str) -> bytes:
    """Play ERA5 for a world that is the same everywhere, 400 m above the sea."""
    name = address.split("/")[-2]
    warmth = surface["2m_temperature"]
    flats = 400 + warmth / lapse * (1 - (PRESSURES / 96_000) ** (287.05 * lapse / GRAVITY))
    profiles = {
        "geopotential": GRAVITY * flats,
        "temperature": warmth - lapse * (flats - 400),
        "specific_humidity": PRESSURES / 2e7,
        "u_component_of_wind": PRESSURES / 1e4,
        "v_component_of_wind": -PRESSURES / 1e4,
    }
    numbers = profiles.get(name, np.array([surface.get(name, 0.0)]))
    world = np.broadcast_to(numbers[:, None, None], (len(numbers), 19, 36))
    return bytes(Blosc().encode(np.ascontiguousarray(world.astype("<f4"))))


@settings(max_examples=25, deadline=None)
@given(st.floats(250, 305), st.floats(0, 400), st.floats(0.1, 0.8), st.floats(200, 2000))
def test_weather_comes_out_of_era5(
    warmth: float, heating: float, rubbing: float, ceiling: float
) -> None:
    """Heights count from the ellipsoid. Warm ground and wind make the air restless."""
    surface = {
        "geopotential_at_surface": 400 * GRAVITY,
        "surface_pressure": 96_000.0,
        "2m_temperature": warmth,
        "2m_dewpoint_temperature": 283.15,
        "10m_u_component_of_wind": 3.0,
        "10m_v_component_of_wind": -4.0,
        "boundary_layer_height": ceiling,
        "friction_velocity": rubbing,
        "instantaneous_surface_sensible_heat_flux": -heating,
    }
    moments = (Seconds(MIDNIGHT), Seconds(MIDNIGHT + 3600))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(weather_module, "GRID", (19, 36))
        texts = weather_texts(
            moments,
            np.array([[50.0, 7], [-20, 350]]),
            np.array([47.0, -30]),
            partial(era5, surface, 0.0065),
        )
    first, second = (
        air_column(read_weather(text), moments[0], Meters(ground))
        for text, ground in zip(texts, (447.03, 370.03), strict=True)
    )
    above = first.heights - first.heights[0]
    assert first.heights - 77 == pytest.approx(second.heights, abs=0.11)
    assert first.heights[0] == pytest.approx(447.03, abs=0.1)
    assert float(first.ceiling) == pytest.approx(447.03 + ceiling, abs=0.1)
    assert (np.diff(first.heights) > 9).all()
    assert above[1] == pytest.approx(10, abs=0.1)
    assert above[2] >= 20
    assert first.pressures[-1] == 30_000
    assert np.interp(5000, above, first.temperatures) == pytest.approx(warmth - 32.5, abs=0.3)
    assert first.pressures[:2] == pytest.approx([96_000, 95_882], abs=5)
    assert first.temperatures[1] == pytest.approx(warmth - 10 * GRAVITY / WARMTH, abs=0.01)
    held = most_vapor(first.temperatures, first.pressures)
    assert first.vapors[:2] == pytest.approx(np.minimum(0.00801, held[:2]), rel=0.01)
    assert first.vapors[2:] == pytest.approx(
        np.minimum(first.pressures[2:] / 2e7, held[2:]), rel=1e-4
    )
    assert first.easts[:2].tolist() == [0, 3]
    assert first.norths[:2].tolist() == [0, -4]
    assert first.easts[2:] == pytest.approx(first.pressures[2:] / 1e4, rel=1e-4)
    assert first.norths[2:] == pytest.approx(-first.pressures[2:] / 1e4, rel=1e-4)
    bubbling = (GRAVITY / warmth * heating / (1.2 * WARMTH) * ceiling) ** (1 / 3)
    fade = np.clip(1 - above / ceiling, 0, 1)
    low = above < ceiling
    gusts = np.sqrt(3.6 * rubbing**2 * fade + 0.35 * bubbling**2 + 0.04)
    assert first.gusts[low] == pytest.approx(gusts[low], rel=1e-3)
    assert first.lifts[0] == pytest.approx(math.sqrt(1.7 * rubbing**2 + 0.0025), rel=1e-3)
    assert (first.lifts[low] <= first.gusts[low]).all()
    high = above > 1.2 * ceiling
    assert first.gusts[high] == pytest.approx(0.2)
    assert first.lifts[high] == pytest.approx(0.05)
    assert first.eddies[low] == pytest.approx(
        np.clip(np.minimum(0.4 * above[low], ceiling / 4), 10, None), rel=1e-3
    )
    assert first.eddies[high] == pytest.approx(10, abs=0.01)
