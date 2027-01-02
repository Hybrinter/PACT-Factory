"""Tests of the clear Earth, against the same light put together by hand and against a satellite."""

import itertools
import math
import re
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import NamedTuple
from unittest.mock import Mock

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.world import earth as earth_module
from pact.bench.world.air import AirCondition, SkyAngles, air_above, air_tables, sun_at
from pact.bench.world.earth import PIXELS_AT_ONCE, ClearEarth
from pact.bench.world.ground import Ground, glare, glitter, narrow_shares, read_ground
from pact.bench.world.orbit import ExperimentState
from pact.bench.world.scene import Optics, TrueView
from pact.bench.world.sightlines import compass, earth_places, ground_at, trace
from pact.bench.world.terrain import Terrain, UnpreparedGroundError, read_terrain
from pact.common.contracts.images import Band
from pact.common.contracts.orbit import Attitude, Position, StationState, Velocity
from pact.common.contracts.units import (
    Degrees,
    Meters,
    MetersPerSecond,
    Pixels,
    Radians,
    Seconds,
)

LAND = Path(__file__).parent / "land"
PHOTO_TAKEN_AT = 1_781_952_408
SMALL = Optics(height=24, width=40, focal_length=Pixels(4000))
CLEAR = AirCondition(haze=0.16, vapor=Meters(0.02))
WIND = MetersPerSecond(4)
BELOW = 49.9884
SHARES = st.integers(0, 8000)

type Values = NDArray[np.float64]


def looking(
    gimbal: float, latitude: float, longitude: float, hour: float = 0, optics: Optics = SMALL
) -> TrueView:
    """Fly east over a place, some hours after the photograph was taken."""
    below = np.array([latitude]), np.array([longitude])
    x, y, z = map(Meters, earth_places(*below, np.array([415_000.0]))[0].tolist())
    along = [MetersPerSecond(7660 * one) for one in compass(*below)[0, 0].tolist()]
    level = Attitude(w=1, x=0, y=0, z=0)
    station = StationState(
        valid_at=Seconds(PHOTO_TAKEN_AT + 3600 * hour),
        position=Position(x=x, y=y, z=z),
        velocity=Velocity(x=along[0], y=along[1], z=along[2]),
        attitude=level,
    )
    return TrueView(
        experiment=ExperimentState(station=station, attitude=level),
        gimbal_angle=Radians(math.radians(gimbal)),
        optics=optics,
    )


def pixels(
    optics: Optics = SMALL, most: int = 400
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """List the middle of every pixel, or of so many rows and columns of a larger image."""
    rows, columns = np.meshgrid(
        np.linspace(0, optics.height - 1, min(optics.height, most), dtype=np.float32),
        np.linspace(0, optics.width - 1, min(optics.width, most), dtype=np.float32),
        indexing="ij",
    )
    return rows, columns


def plane(height: float, north: float = 0, east: float = 0) -> Terrain:
    """Tilt a piece of land around 50 degrees north and 7 degrees east. Slopes are rises per 1."""
    rows, columns = np.meshgrid(np.arange(-40, 41), np.arange(-120, 121), indexing="ij")
    width = math.cos(math.radians(46))
    heights = height + 111_320 / 10 * (north * rows + east * columns * width)
    heights = np.clip(heights, height - 20_000, height + 20_000)
    return Terrain(
        south=Degrees(46),
        west=Degrees(-5),
        row_spacing=Degrees(0.1),
        column_spacing=Degrees(0.1),
        heights=heights.astype(np.float32),
    )


def even(shares: list[int]) -> Ground:
    """Color all land the same."""
    return Ground(
        south=Degrees(45),
        west=Degrees(-6),
        row_spacing=Degrees(1),
        column_spacing=Degrees(1),
        shares=np.tile(np.array(shares, dtype=np.uint16), (11, 27, 1)),
        zenith=Degrees(30),
    )


class Plane(NamedTuple):
    """Evenly colored land or water on a slope, and the wind over it."""

    terrain: Terrain
    color: list[int]
    slopes: tuple[float, float] = (0, 0)
    wind: MetersPerSecond = WIND

    def light(self, view: TrueView, band: Band, most: int = 40) -> Values:
        """Look at it with the code under test."""
        earth = ClearEarth(self.terrain, even(self.color), CLEAR, self.wind)
        found = earth.light(view, band, *pixels(view.optics, most))
        return found.reshape(-1, found.shape[-1]).astype(np.float64)


def by_hand(view: TrueView, band: Band, plane: Plane, most: int = 40) -> Values:
    """Add up the light of one evenly colored plane, for every pixel by itself."""
    terrain, color, slopes, wind = plane
    places = ground_at(trace(view, terrain), *pixels(view.optics, most))
    north = float(terrain.south) + places.north.ravel().astype(np.float64)
    east = float(terrain.west) + places.east.ravel().astype(np.float64)
    ways = compass(north, east)
    sun = sun_at(view.experiment.station.valid_at)
    station = view.experiment.station.position
    eye = np.array([float(station.x), float(station.y), float(station.z)])
    lines = eye - earth_places(north, east, np.zeros_like(north))
    lines /= np.linalg.norm(lines, axis=1, keepdims=True)
    up = ways[:, 2]
    high, seen = up @ sun.direction, np.sum(up * lines, axis=1)
    level = (sun.direction @ lines.T - high * seen) / np.sqrt((1 - high**2) * (1 - seen**2))
    angles = SkyAngles(
        zeniths=np.degrees(np.arccos(high)),
        views=np.degrees(np.arccos(seen)),
        azimuths=np.degrees(np.arccos(np.clip(-level, -1, 1))),
    )
    air = air_above(air_tables(), band, CLEAR, angles)
    at = np.maximum(places.heights.ravel(), 0) / 250
    low = at.astype(int)

    def here(table: Values) -> Values:
        every = np.arange(len(at)) if table.shape[2] > 1 else 0
        return (
            table[low, :, every] * (low + 1 - at)[:, None]
            + table[low + 1, :, every] * (at - low)[:, None]
        )

    tilt = math.sqrt(1 + slopes[0] ** 2 + slopes[1] ** 2)
    facing = (
        high - slopes[0] * (ways[:, 1] @ sun.direction) - slopes[1] * (ways[:, 0] @ sun.direction)
    ) / tilt
    share = narrow_shares(np.array([color], dtype=np.float32) / np.float32(10_000), band)
    turned = narrow_shares(glare(angles, Degrees(30)).astype(np.float32), band)
    direct = here(air.directs)
    lit = direct * (turned * np.maximum(facing, 0)[:, None] + here(air.skies))
    blurred = direct * here(air.blurs) * (high[:, None] + here(air.skies))
    waves = direct * high[:, None] * glitter(angles, wind)[:, None] * color[-1] / 10_000
    ground = share * (lit + blurred) / (1 - share * here(air.returns))
    return float(sun.brightness) * (here(air.paths) + ground + waves)


def test_tilted_land_and_water_match_by_hand() -> None:
    """Fast deterministic check of ClearEarth sky angles, slopes, glitter, nearby and wrapping."""
    terrain = plane(1500, 0.06, -0.05)
    color = [500, 800, 700, 3000, 2000, 4000]
    land = Plane(terrain, color, (0.06, -0.05))
    view = looking(55.0, 50, 7, 2.5)
    earth = ClearEarth(terrain, even(color), CLEAR, WIND)
    rows, columns = pixels(SMALL, 4)
    for band in Band:
        np.testing.assert_allclose(
            land.light(view, band, most=4),
            by_hand(view, band, land, most=4),
            rtol=0.005,
            atol=1e-3,
        )
        lighting = earth.lighting(view, band)
        parts = earth.parts(lighting, band, rows.ravel(), columns.ravel())
        places = ground_at(lighting.traced, rows, columns)
        north = float(terrain.south) + places.north.ravel().astype(np.float64)
        east = float(terrain.west) + places.east.ravel().astype(np.float64)
        ways = compass(north, east)
        sun = sun_at(view.experiment.station.valid_at)
        station = view.experiment.station.position
        eye = np.array([float(station.x), float(station.y), float(station.z)])
        lines = eye - earth_places(north, east, np.zeros_like(north))
        lines /= np.linalg.norm(lines, axis=1, keepdims=True)
        up = ways[:, 2]
        high, seen = up @ sun.direction, np.sum(up * lines, axis=1)
        level = (sun.direction @ lines.T - high * seen) / np.sqrt((1 - high**2) * (1 - seen**2))
        angles = SkyAngles(
            zeniths=np.degrees(np.arccos(high)),
            views=np.degrees(np.arccos(seen)),
            azimuths=np.degrees(np.arccos(np.clip(-level, -1, 1))),
        )
        air = air_above(air_tables(), band, CLEAR, angles)
        at = np.maximum(places.heights.ravel(), 0) / 250
        low = at.astype(int)
        every = np.arange(len(at))
        direct = (
            air.directs[low, :, every] * (low + 1 - at)[:, None]
            + air.directs[low + 1, :, every] * (at - low)[:, None]
        )
        skies = (
            air.skies[low, :, every] * (low + 1 - at)[:, None]
            + air.skies[low + 1, :, every] * (at - low)[:, None]
        )
        blurs = (
            air.blurs[low, :, every] * (low + 1 - at)[:, None]
            + air.blurs[low + 1, :, every] * (at - low)[:, None]
        )
        returns = (
            air.returns[low, :, 0] * (low + 1 - at)[:, None]
            + air.returns[low + 1, :, 0] * (at - low)[:, None]
        )
        share = narrow_shares(np.array([color], dtype=np.float32) / np.float32(10_000), band)
        expected_nearby = (
            float(sun.brightness)
            * share
            * direct
            * (high[:, None] + skies + blurs * (high[:, None] + skies))
            / (1 - share * returns)
        )
        np.testing.assert_allclose(parts.nearby, expected_nearby, rtol=0.01, atol=1e-3)
    wrapped = replace(
        even([800] * 6), west=Degrees(-189), shares=np.full((11, 20, 6), 800, dtype=np.uint16)
    )
    east_view = looking(90.0, 50, 179.0, 0)
    east_terrain = replace(plane(20), west=Degrees(170))
    shifted = replace(wrapped, west=Degrees(171))
    np.testing.assert_allclose(
        ClearEarth(east_terrain, wrapped, CLEAR, WIND).light(
            east_view, Band.VISIBLE, *pixels(SMALL, 4)
        ),
        ClearEarth(east_terrain, shifted, CLEAR, WIND).light(
            east_view, Band.VISIBLE, *pixels(SMALL, 4)
        ),
        rtol=1e-6,
        atol=1e-12,
    )
    tiny_terrain = Terrain(
        south=Degrees(49.9),
        west=Degrees(6.9),
        row_spacing=Degrees(0.05),
        column_spacing=Degrees(0.05),
        heights=np.full((5, 5), 100.0, dtype=np.float32),
    )
    with pytest.raises(UnpreparedGroundError):
        ClearEarth(tiny_terrain, even(color), CLEAR, WIND).lighting(
            looking(60.0, 50, 7), Band.VISIBLE
        )


@settings(max_examples=12, deadline=None)
@given(
    st.sampled_from(list(Band)),
    st.tuples(st.floats(40, 130), st.floats(-4, 5)),
    st.sampled_from([0.0, 400.0, 3000.0]),
    st.tuples(st.floats(-0.01, 0.01), st.floats(-0.01, 0.01)),
    st.lists(SHARES, min_size=6, max_size=6),
)
def test_light_adds_up(
    band: Band,
    when: tuple[float, float],
    height: float,
    slopes: tuple[float, float],
    color: list[int],
) -> None:
    """The air, the ground, its surroundings, its slope and waves on water each add their part."""
    terrain = plane(height + 1200, *slopes)
    view = looking(when[0], 50, 7, when[1])
    land = Plane(terrain, color, slopes)
    np.testing.assert_allclose(
        land.light(view, band, most=12),
        by_hand(view, band, land, most=12),
        rtol=0.005,
        atol=1e-3,
    )


WIDE = Optics(height=1024, width=1280, focal_length=Pixels(10_000))


@settings(max_examples=5, deadline=None)
@given(
    st.sampled_from(list(Band)),
    st.tuples(st.floats(45, 135), st.floats(-5, 6)),
    st.floats(0.5, 12),
    st.sampled_from([[0, 0, 0, 0, 0, 10_000], [300, 500, 400, 3000, 1500, 0]]),
)
def test_light_adds_up_in_a_full_image(
    band: Band, when: tuple[float, float], wind: float, color: list[int]
) -> None:
    """Over water, the glitter of the Sun fades by many powers of ten within one image."""
    land = Plane(plane(20), color, wind=MetersPerSecond(wind))
    view = looking(when[0], 50, 7, when[1], WIDE)
    np.testing.assert_allclose(
        land.light(view, band, most=16),
        by_hand(view, band, land, most=16),
        rtol=0.005,
        atol=1e-3,
    )


@settings(max_examples=5, deadline=None)
@given(
    st.sampled_from(list(Band)),
    st.floats(-0.6, 0.6),
    st.sampled_from([45.0, 90.0, 135.0]),
    st.integers(0, 1),
)
def test_the_sun_rises_and_sets_gently(band: Band, late: float, gimbal: float, end: int) -> None:
    """Within one image, the Sun can be up on one side and down on the other."""
    water = Plane(plane(20), [0, 0, 0, 0, 0, 10_000])
    light = water.light(looking(gimbal, 50, 7, (-7.18, 9.09)[end] + late, WIDE), band, most=16)
    brightest = water.light(looking(90, 50, 7, 0, WIDE), band, most=4).max(axis=0)
    assert np.isfinite(light).all()
    assert (light < brightest).all()


@settings(max_examples=8, deadline=None)
@given(st.sampled_from(list(Band)), st.floats(-175, 535), st.integers(-1, 1))
def test_longitudes_count_from_anywhere(band: Band, longitude: float, turns: int) -> None:
    """Heights, colors and the map of the whole world agree, and single pixels do not jump."""
    width = 0.0002
    sloped = replace(
        even([0] * 6),
        west=Degrees(longitude - 200 * width + 360 * turns),
        column_spacing=Degrees(width),
        shares=np.tile(20 * np.arange(401, dtype=np.uint16), (11, 6, 1)).swapaxes(1, 2),
    )
    terrain = replace(plane(20), west=Degrees(longitude - 12))
    near = replace(SMALL, focal_length=Pixels(80_000))
    view = looking(90, 50, longitude, 24 - longitude % 360 / 15, near)
    light = ClearEarth(terrain, sloped, CLEAR, WIND).light(view, band, *pixels())
    steps = np.diff(light, axis=0)
    assert (np.abs(np.diff(steps, axis=0)) < 0.05 * np.abs(steps).mean(axis=(0, 1))).all()
    world = replace(
        even([800] * 6),
        west=Degrees(-180),
        shares=np.full((11, 361, 6), 800, dtype=np.uint16),
    )
    alike = [
        ClearEarth(terrain, ground, CLEAR, WIND).light(view, band, *pixels())
        for ground in (world, replace(even([800] * 6), west=Degrees(longitude - 13 + 360 * turns)))
    ]
    np.testing.assert_allclose(alike[0], alike[1], rtol=1e-6, atol=1e-12)


def spotted(cells: int) -> Ground:
    """Put a dark square in the middle of bright land, with points 0.0002 degrees apart."""
    shares = np.full((400, 400, 6), 5000, dtype=np.uint16)
    shares[..., -1] = 0
    middle = slice(200 - cells, 200 + cells)
    shares[middle, middle, :5] = 500
    return Ground(
        south=Degrees(49.96),
        west=Degrees(6.96),
        row_spacing=Degrees(0.0002),
        column_spacing=Degrees(0.0002),
        shares=shares,
        zenith=Degrees(30),
    )


@settings(max_examples=5, deadline=None)
@given(st.sampled_from(list(Band)), st.floats(-3, 4))
def test_bright_land_brightens_dark_land_nearby(band: Band, hour: float) -> None:
    """Air blurs the edge of a dark square. The middle of a large one does not notice it."""
    terrain, view = plane(100), looking(90, BELOW, 7, hour)
    middle = np.array([[11.5]], dtype=np.float32), np.array([[19.5]], dtype=np.float32)
    small, large = (
        ClearEarth(terrain, spotted(cells), CLEAR, WIND).light(view, band, *middle)[0, 0]
        for cells in (8, 120)
    )
    dark = ClearEarth(terrain, even([500] * 5 + [0]), CLEAR, WIND).light(view, band, *middle)[0, 0]
    bright = ClearEarth(terrain, even([5000] * 5 + [0]), CLEAR, WIND).light(view, band, *middle)
    assert large == pytest.approx(dark, rel=0.01)
    assert (small > large).all()
    assert (small - dark < 0.3 * (bright[0, 0] - dark)).all()


@settings(max_examples=10, deadline=None)
@given(st.lists(st.sampled_from([0, 1]), min_size=1, max_size=5))
def test_a_view_is_traced_once(hours: list[int]) -> None:
    """Cameras ask for an image in parts, and tracing takes longer than the light of a part."""
    traced = Mock(wraps=trace)
    earth = ClearEarth(plane(100), even([500] * 6), CLEAR, WIND)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(earth_module, "trace", traced)
        for hour in hours:
            earth.light(looking(90, 50, 7, hour), Band.SWIR, *pixels())
            earth.light(looking(90, 50, 7, hour), Band.SWIR, *pixels())
    changes = sum(one != other for one, other in itertools.pairwise(hours))
    assert traced.call_count == 1 + changes


@settings(max_examples=5, deadline=None)
@given(st.sampled_from(list(Band)), st.integers(1, 9))
def test_every_direction_has_its_own_light(band: Band, step: int) -> None:
    """It does not matter which others are asked for, in which order, or what was asked before."""
    earth = ClearEarth(plane(100), spotted(9), CLEAR, WIND)
    large = Optics(height=300, width=400, focal_length=Pixels(40_000))
    assert 2 * PIXELS_AT_ONCE < 300 * 400
    view, later = (looking(90, BELOW, 7, hour, large) for hour in (0, 4))
    rows, columns = pixels(large)
    whole = earth.light(view, band, rows, columns)
    evening = earth.light(later, band, rows, columns)
    some = earth.light(view, band, rows[::-step, ::7], columns[::-step, ::7])
    assert whole.shape == (300, 400, 3 if band is Band.VISIBLE else 6)
    assert whole.dtype == np.float32
    np.testing.assert_allclose(some, whole[::-step, ::7], rtol=1e-4, atol=1e-12)
    assert evening.mean() < 0.8 * whole.mean()


@settings(deadline=None)
@given(st.text())
def test_a_clear_earth_has_no_plumes(name: str) -> None:
    """So none can be taken out of view."""
    earth = ClearEarth(plane(100), even([500] * 6), CLEAR, WIND)
    view = looking(70 + len(name), 50, 7, len(name) / 9)
    assert earth.truth(view, Band.VISIBLE, *pixels()) == ()
    with pytest.raises(KeyError, match=re.escape(repr(name))):
        earth.without(name)


@settings(max_examples=15, deadline=None)
@given(st.floats(50.1, 51), st.sampled_from(list(Band)))
def test_land_without_colors_is_refused(latitude: float, band: Band) -> None:
    """Heights reach further than colors here."""
    patch = Ground(
        south=Degrees(49.96),
        west=Degrees(6.96),
        row_spacing=Degrees(0.002),
        column_spacing=Degrees(0.002),
        shares=np.full((40, 40, 6), 5000, dtype=np.uint16),
        zenith=Degrees(30),
    )
    earth = ClearEarth(plane(100), patch, CLEAR, WIND)
    with pytest.raises(UnpreparedGroundError, match="leave the known ground"):
        earth.light(looking(90, latitude, 7), band, *pixels())


@settings(max_examples=8, deadline=None)
@given(
    st.sampled_from(list(Band)),
    st.floats(88, 92),
    st.tuples(st.floats(-0.2, 0.2), st.floats(-0.2, 0.2)),
    st.lists(SHARES, min_size=6, max_size=6),
)
def test_light_adds_up_on_steep_land(
    band: Band, gimbal: float, slopes: tuple[float, float], color: list[int]
) -> None:
    """One view then reaches over many heights, each with its own air above it."""
    terrain = plane(4000, *slopes)
    view = looking(gimbal, 50, 7)
    land = Plane(terrain, color, slopes)
    np.testing.assert_allclose(
        land.light(view, band, most=12),
        by_hand(view, band, land, most=12),
        rtol=0.005,
        atol=1e-3,
    )


@cache
def real_land() -> tuple[Terrain, Ground]:
    """Load the Rhine and the hills beside it near Bonn."""
    return (
        read_terrain((LAND / "terrain.csv").read_text(encoding="utf-8")),
        read_ground((LAND / "ground.csv").read_text(encoding="utf-8")),
    )


CLOSE = Optics(height=100, width=100, focal_length=Pixels(28_986))


def over_the_rhine(hour: float = 0) -> TrueView:
    """Look straight down on the middle of the real land."""
    return looking(90, 50.6565, 7.2029, hour, CLOSE)


def test_real_land_is_as_bright_as_a_satellite_measured() -> None:
    """Sentinel-2 took the photograph in the same minute, and its light still holds the air.

    Only its green and its band at 1610 nm are close enough to ours to compare them.
    """
    terrain, ground = real_land()
    earth = ClearEarth(terrain, ground, CLEAR, WIND)
    view = over_the_rhine()
    high = math.cos(math.radians(28.66)) * sun_at(Seconds(PHOTO_TAKEN_AT)).brightness / np.pi
    places = ground_at(trace(view, terrain), *pixels(CLOSE))
    wanted = {(Band.VISIBLE, 1): 0.0797, (Band.SWIR, 5): 0.1460}
    assert places.heights.min() == pytest.approx(92, abs=5)
    for (band, which), measured in wanted.items():
        light = earth.light(view, band, *pixels(CLOSE))[..., which]
        sunlight = air_tables().sunlight[which + (3 if band is Band.SWIR else 0)]
        assert np.median(light) / sunlight / high == pytest.approx(measured, rel=0.1)
