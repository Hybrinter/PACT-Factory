"""Tests of the Sun and of light in air, against the calendar and the full computation."""

import dataclasses
import datetime as dt
import math
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.scenery.scattering import HAZE, AirCase, scattered, sphere_optics
from pact.bench.scenery.tables import band_wavelengths
from pact.bench.world import air
from pact.bench.world.air import (
    LEVEL_STEP,
    NARROW_BANDS,
    AirAbove,
    AirCondition,
    AirTables,
    SkyAngles,
    air_above,
    air_tables,
    read_air,
    sun_at,
)
from pact.common.contracts.images import Band
from pact.common.contracts.units import Degrees, Meters, Seconds

CLEAR = AirCondition(haze=0.1, vapor=Meters(0.015))


def angles(zenith: float, view: float = 0, azimuth: float = 90) -> SkyAngles:
    """Look from one direction."""
    return SkyAngles(
        zeniths=np.array([zenith], dtype=np.float64),
        views=np.array([view], dtype=np.float64),
        azimuths=np.array([azimuth], dtype=np.float64),
    )


def brightness(above: AirAbove, zenith: float, share: float, level: int = 0) -> NDArray[np.float64]:
    """Work out how bright a large flat surface looks, by the formula of `AirAbove`."""
    lit = math.cos(math.radians(zenith)) + above.skies[level, :, 0]
    surface = above.directs[level, :, 0] * (1 + above.blurs[level, :, 0]) * share * lit
    return above.paths[level, :, 0] + surface / (1 - above.returns[level, :, 0] * share)


def without_gases(tables: AirTables) -> AirTables:
    """Let all light through the gases."""
    gases = {name: np.ones_like(curve) for name, curve in tables.gases.items()}
    return dataclasses.replace(tables, gases=gases)


@pytest.mark.parametrize(
    ("day", "latitude", "nearness"),
    [("2026-03-20T14:46", 0, 1.009), ("2026-06-21T08:25", 23.44, 0.968)],
)
def test_the_sun_keeps_to_the_calendar(day: str, latitude: float, nearness: float) -> None:
    """It stands over the equator at the equinox and over the tropic at the solstice."""
    moment = dt.datetime.fromisoformat(day).replace(tzinfo=dt.UTC)
    sun = sun_at(Seconds(moment.timestamp()))
    assert math.degrees(math.asin(sun.direction[2])) == pytest.approx(latitude, abs=0.02)
    east = math.degrees(math.atan2(sun.direction[1], sun.direction[0]))
    hours = moment.hour + moment.minute / 60
    assert east == pytest.approx((12 - hours) * 15, abs=2)
    assert sun.brightness == pytest.approx(nearness, abs=0.002)


@given(st.floats(1_769_904_000, 1_785_542_400))
def test_the_sun_is_one_direction_over_the_tropics(moment: float) -> None:
    """Its brightness changes by 7% in a year."""
    sun = sun_at(Seconds(moment))
    assert np.linalg.norm(sun.direction) == pytest.approx(1)
    assert abs(math.degrees(math.asin(sun.direction[2]))) < 23.5
    assert 0.965 < sun.brightness < 1.035


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Keep the optics of the haze for all tests."""
    return tmp_path_factory.mktemp("haze")


@settings(max_examples=6, deadline=None)
@given(
    st.sampled_from(list(Band)),
    st.floats(0, 0.9),
    st.integers(0, 30),
    st.tuples(st.integers(0, 84), st.integers(0, 72), st.integers(0, 180)),
)
def test_the_tables_give_what_the_full_computation_gives(
    folder: Path,
    band: Band,
    haze: float,
    level: int,
    sky: tuple[int, int, int],
) -> None:
    """Between the nodes, brightness is off by at most 8%, or 15% with the Sun below 20 degrees.

    Of 125 cases in each camera with a higher Sun, 95% were within 2%. The worst was off by 6.4%.
    """
    zenith, view, azimuth = sky
    tables = without_gases(air_tables())
    clear = AirCondition(haze=haze, vapor=Meters(0))
    above = air_above(tables, band, clear, angles(zenith, view, azimuth))
    waves = np.stack([band_wavelengths(edges) for edges in NARROW_BANDS[band]])
    optics = sphere_optics(HAZE, waves.ravel(), folder)
    case = AirCase(haze=haze, height=Meters(level * LEVEL_STEP), zenith=Degrees(zenith))
    light = scattered(
        waves.ravel(), optics, case, np.array([view * 1.0]), np.array([azimuth * 1.0])
    )
    back = AirCase(haze=haze, height=case.height, zenith=Degrees(view))
    rising = scattered(waves.ravel(), optics, back, np.zeros(1), np.zeros(1)).totals
    sun = math.cos(math.radians(zenith))
    for share in (0.03, 0.3):
        whole = light.paths[:, 0, 0] + share * sun * light.totals * rising / (
            1 - share * light.returns
        )
        first = 0 if band is Band.VISIBLE else 3
        sunlight = tables.sunlight[first : first + len(waves)] / np.pi
        expected = whole.reshape(waves.shape).mean(axis=1) * sunlight
        assert brightness(above, zenith, share, level) == pytest.approx(
            expected, rel=0.08 if zenith <= 70 else 0.15
        )


@settings(max_examples=30, deadline=None)
@given(
    st.sampled_from([("vapor", 2100), ("mixed", 8000), ("ozone", 1e12)]),
    st.sampled_from(list(Band)),
    st.integers(0, 64),
    st.floats(0, 85),
    st.floats(0, 78),
)
def test_gases_swallow_light_on_both_ways(
    gas: tuple[str, float], band: Band, level: int, zenith: float, view: float
) -> None:
    """If its thickness grew with the root of its amount and fell with height, one would see it."""
    name, depth = gas
    clean = without_gases(air_tables())
    first = 0 if band is Band.VISIBLE else 3
    weaker = 0 if name == "ozone" else 1 / 20_000
    strengths = np.arange(1, 10) / 1000 * (1 - weaker * clean.heights[:, None])
    shares = np.exp(-strengths.T[..., None] * np.sqrt(clean.amounts[name]))
    tables = dataclasses.replace(clean, gases={**clean.gases, name: shares})
    from_there = angles(zenith, view)
    before, after = (air_above(one, band, CLEAR, from_there) for one in (clean, tables))
    sines = np.sin(np.radians([zenith, view])) * 6371 / 6379
    amount = math.exp(-level * 250 / depth) * np.sum(1 / np.sqrt(1 - sines**2))
    crossed = 15 * amount if name == "vapor" else amount
    here = np.arange(1, 10)[first : first + len(NARROW_BANDS[band])] / 1000
    expected = np.exp(-here * (1 - weaker * level * 250) * math.sqrt(crossed))
    assert after.directs[level, :, 0] == pytest.approx(before.directs[level, :, 0] * expected)
    dimmer = after.paths[level, :, 0] / before.paths[level, :, 0]
    assert (dimmer <= 1).all()
    assert (dimmer >= expected - 1e-9).all()
    if name == "ozone":
        assert dimmer == pytest.approx(expected)


@settings(max_examples=15, deadline=None)
@given(st.sampled_from(list(Band)), st.floats(85, 90), st.floats(90, 180))
def test_the_sun_fades_evenly_before_it_sets(band: Band, low: float, night: float) -> None:
    """At night, nothing shines. Until then, the light falls with the height of the Sun."""
    last, dusk, dark = (
        air_above(air_tables(), band, CLEAR, angles(zenith, 30)) for zenith in (85, low, night)
    )
    share = math.cos(math.radians(low)) / math.cos(math.radians(85))
    clean = without_gases(air_tables())
    bright, dim = (air_above(clean, band, CLEAR, angles(zenith, 30)) for zenith in (85, low))
    assert dim.paths == pytest.approx(bright.paths * share)
    assert dim.directs == pytest.approx(bright.directs * share)
    assert (dusk.paths <= last.paths * (1 + 1e-9)).all()
    assert dark.paths.max() < 1e-12
    assert dark.directs.max() < 1e-12


@settings(max_examples=12, deadline=None)
@given(st.integers(0, 2834))
def test_a_table_with_a_missing_row_is_refused(row: int) -> None:
    """The file says nothing about its own size, so the numbers have to fill a full grid."""
    records = Path(air.__file__).parent / "records"
    lines = (records / "air.csv").read_text(encoding="utf-8").splitlines()
    del lines[row + 1]
    with pytest.raises(ValueError, match="reshape"):
        read_air("\n".join(lines), "band,gas,level,amount,share\n0,vapor,0,0,1")
