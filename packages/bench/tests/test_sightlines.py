"""Tests of the simulated geometry, against calculations by hand and satkit's own ellipsoid."""

import dataclasses
import math

import numpy as np
import pytest
import satkit
from hypothesis import given, settings
from hypothesis import strategies as st

from pact.bench.world.attitude import turned_by
from pact.bench.world.orbit import ExperimentState
from pact.bench.world.scene import Optics, TrueView
from pact.bench.world.sightlines import (
    appears_at,
    compass,
    earth_places,
    geodetic,
    ground_at,
    pixels_of,
    places_at,
    trace,
)
from pact.bench.world.terrain import Terrain, UnpreparedGroundError
from pact.common.contracts.orbit import Attitude, Position, StationState, Velocity
from pact.common.contracts.units import (
    Degrees,
    Meters,
    MetersPerSecond,
    Pixels,
    Radians,
    Seconds,
)

LEVEL = Attitude(w=1, x=0, y=0, z=0)
SMALL = Optics(height=96, width=160, focal_length=Pixels(1000))
EQUATOR = 6_378_137.0
HEIGHT = 415_000.0
CELL = 1 / 1200


def place(latitude: float, longitude: float, height: float) -> Position:
    """Turn a place on the ellipsoid into coordinates, with satkit."""
    x, y, z = satkit.itrfcoord(
        latitude_deg=latitude, longitude_deg=longitude, altitude=height
    ).vector.tolist()
    return Position(x=Meters(x), y=Meters(y), z=Meters(z))


def view(
    gimbal: float,
    attitude: Attitude = LEVEL,
    optics: Optics = SMALL,
    above: tuple[float, float] = (0, 0),
) -> TrueView:
    """Look down from above a latitude and longitude, flying east."""
    sine, cosine = math.sin(math.radians(above[1])), math.cos(math.radians(above[1]))
    station = StationState(
        valid_at=Seconds(0),
        position=place(*above, HEIGHT),
        velocity=Velocity(
            x=MetersPerSecond(-7660 * sine), y=MetersPerSecond(7660 * cosine), z=MetersPerSecond(0)
        ),
        attitude=LEVEL,
    )
    return TrueView(
        experiment=ExperimentState(station=station, attitude=attitude),
        gimbal_angle=Radians(math.radians(gimbal)),
        optics=optics,
    )


def ahead(off_nadir: float, height: float = 0) -> float:
    """Work out by hand how many degrees ahead a line of sight meets a round Earth."""
    radius = EQUATOR + height
    return (
        math.degrees(math.asin((EQUATOR + HEIGHT) / radius * math.sin(math.radians(off_nadir))))
        - off_nadir
    )


def level_ground(
    height: float, longitude: float, size: int = 80, cell: float = 1 / 20, latitude: float = 0
) -> Terrain:
    """Make a plateau around a place."""
    return Terrain(
        south=Degrees(latitude - size / 2 * cell),
        west=Degrees(longitude - size / 2 * cell),
        row_spacing=Degrees(cell),
        column_spacing=Degrees(cell),
        heights=np.full((size, size), height, dtype=np.float32),
    )


@given(
    st.lists(
        st.tuples(st.floats(-89, 89), st.floats(-180, 180), st.floats(-500, 500_000)),
        min_size=1,
        max_size=4,
    )
)
def test_places_and_their_compass_agree_with_satkit(
    places: list[tuple[float, float, float]],
) -> None:
    """Small steps east, north and up lead where the compass points."""
    known = np.array(places)
    found = earth_places(*known.T)
    ways = compass(known[:, 0], known[:, 1])
    for row, (latitude, longitude, height) in enumerate(places):
        here = place(latitude, longitude, height)
        assert found[row] == pytest.approx([here.x, here.y, here.z], abs=1e-3)
        steps = (
            place(latitude, longitude + 1e-4, height),
            place(latitude + 1e-4, longitude, height),
            place(latitude, longitude, height + 10),
        )
        for way, there in zip(ways[row], steps, strict=True):
            along = np.array([there.x - here.x, there.y - here.y, there.z - here.z])
            assert way == pytest.approx(along / np.linalg.norm(along), abs=1e-4)


@given(st.floats(30, 120), st.floats(-2, 2))
def test_a_place_ahead_is_in_the_middle_or_above_it(gimbal: float, higher: float) -> None:
    """The gimbal looks at it by hand, and what lies further ahead stands higher in the image."""
    off_nadir = 90 - gimbal
    found = appears_at(place(0, ahead(off_nadir + higher), 0), view(gimbal))
    assert found is not None
    assert float(found[0]) == pytest.approx(47.5 - 1000 * math.tan(math.radians(higher)), abs=0.01)
    assert float(found[1]) == pytest.approx(79.5, abs=0.01)


def test_starboard_is_to_the_right() -> None:
    """Flying east, starboard is south."""
    south = appears_at(place(-0.1, 0, 0), view(90))
    assert south is not None
    assert float(south[1]) > 90
    assert float(south[0]) == pytest.approx(47.5, abs=0.01)


@pytest.mark.parametrize(
    ("yaw", "pitch", "roll", "row", "column"),
    [(0, 1, 0, 1, 0), (0, 0, 1, 0, 1), (0, -1, 0, -1, 0), (90, 0, 0, 0, 0)],
)
def test_turning_the_experiment_moves_the_image(
    yaw: float, pitch: float, roll: float, row: int, column: int
) -> None:
    """With its front up, a place below sinks in the image. With starboard down, it moves right."""
    turned = turned_by(LEVEL, Degrees(yaw), Degrees(pitch), Degrees(roll))
    found = appears_at(place(0, 0, 0), view(90, turned))
    assert found is not None
    shift = 1000 * math.tan(math.radians(1))
    assert float(found[0]) == pytest.approx(47.5 + row * shift, abs=0.01)
    assert float(found[1]) == pytest.approx(79.5 + column * shift, abs=0.01)


@given(st.floats(-89, 89), st.floats(-179.9, 179.9), st.floats(-400, 9000))
def test_latitude_and_longitude_come_back(north: float, east: float, height: float) -> None:
    """As satkit turned them into a place."""
    found = geodetic(place(north, east, height))
    assert float(found[0]) == pytest.approx(north, abs=1e-8)
    assert float(found[1]) == pytest.approx(east, abs=1e-8)


@given(st.floats(50, 130), st.floats(-60, 155), st.floats(-60, 220), st.floats(-400, 9000))
def test_lines_of_sight_come_down_where_their_pixels_are(
    gimbal: float, row: float, column: float, height: float
) -> None:
    """Also beside the image, and places that move a little move as `pixels_of` tells."""
    rows, columns = np.array([row, 20.0]), np.array([column, 90.0])
    places = places_at(view(gimbal), rows, columns, Meters(height))
    pixels, changes = pixels_of(view(gimbal), places)
    assert pixels == pytest.approx(np.stack([rows, columns], axis=-1), abs=1e-6)
    radii = np.array([EQUATOR, EQUATOR, 6_356_752.314245]) + height
    assert np.sum((places / radii) ** 2, axis=1) == pytest.approx(np.ones(2), abs=1e-9)
    for axis in range(3):
        moved = places + 10.0 * np.eye(3)[axis]
        assert (pixels_of(view(gimbal), moved)[0] - pixels) / 10 == pytest.approx(
            changes[:, :, axis], abs=1e-6
        )


def test_lines_that_pass_the_earth_never_come_down() -> None:
    """Looking forward, the Earth is far below."""
    with pytest.raises(UnpreparedGroundError, match="passes the Earth by"):
        places_at(view(0), np.array([47.0]), np.array([79.0]), Meters(0))


@pytest.mark.parametrize(
    ("latitude", "longitude"), [(0, 1), (0, -1), (1, 0), (-1, 0), (0, 180), (0, 60)]
)
def test_places_outside_the_image_do_not_appear(latitude: float, longitude: float) -> None:
    """Neither beside it nor on the other side of the Earth."""
    assert appears_at(place(latitude, longitude, 0), view(90)) is None


@given(st.floats(-50, 50), st.floats(-24, 24), st.floats(-24, 24))
def test_only_places_before_the_horizon_appear(latitude: float, north: float, east: float) -> None:
    """They appear exactly if the station stands above the horizon there, as satkit sees it."""
    there = satkit.itrfcoord(latitude_deg=latitude + north, longitude_deg=east, altitude=0)
    eye = satkit.itrfcoord(latitude_deg=latitude, longitude_deg=0, altitude=HEIGHT)
    up = float((there.qenu2itrf.conj() * (eye.vector - there.vector))[2])
    wide = Optics(height=10_000, width=10_000, focal_length=Pixels(100))
    found = appears_at(place(latitude + north, east, 0), view(90, optics=wide, above=(latitude, 0)))
    assert (found is not None) == (up > 0)


def test_what_lies_behind_the_cameras_does_not_appear() -> None:
    """Looking 60 degrees ahead, a place far back would otherwise show up mirrored."""
    wide = Optics(height=10_000, width=10_000, focal_length=Pixels(100))
    assert appears_at(place(0, -15, 0), view(30, optics=wide)) is None
    assert appears_at(place(0, 15, 0), view(30, optics=wide)) is not None


@pytest.mark.parametrize(("away", "is_seen"), [(0.49, True), (0.51, False)])
def test_an_image_ends_at_the_outer_edge_of_its_pixels(away: float, *, is_seen: bool) -> None:
    """A place half a pixel beyond the middle of the last row or column is still in it."""
    for rows, columns in ((47.5 + away, 0), (0, 79.5 + away)):
        tilted = turned_by(
            LEVEL,
            Degrees(0),
            Degrees(math.degrees(math.atan(rows / 1000))),
            Degrees(math.degrees(math.atan(columns / 1000))),
        )
        assert (appears_at(place(0, 0, 0), view(90, tilted)) is not None) == is_seen


@settings(max_examples=25, deadline=None)
@given(
    st.floats(45, 100),
    st.floats(0, 4000),
    st.floats(-8, 104),
    st.floats(-8, 168),
    st.floats(-50, 50),
)
def test_every_pixel_shows_a_place_that_appears_in_it(
    gimbal: float, height: float, row: float, column: float, latitude: float
) -> None:
    """Ground and image agree within a twentieth of a pixel, with satkit's ellipsoid between."""
    turned = turned_by(LEVEL, Degrees(-3.5), Degrees(2), Degrees(-1))
    above = latitude, 170.0
    eye = view(gimbal, turned, above=above)
    east = 170 + ahead(90 - gimbal + 2, height) / math.cos(math.radians(latitude))
    ground = level_ground(height, east, 240, latitude=latitude)
    seen = ground_at(
        trace(eye, ground), np.array([[row]], dtype=np.float32), np.array([[column]], np.float32)
    )
    assert float(seen.heights[0, 0]) == pytest.approx(height, abs=0.5)
    there = place(
        float(ground.south) + float(seen.north[0, 0]),
        float(ground.west) + float(seen.east[0, 0]),
        height,
    )
    wide = Optics(height=196, width=260, focal_length=Pixels(1000))
    found = appears_at(there, view(gimbal, turned, wide, above))
    assert found is not None
    assert float(found[0]) - 50 == pytest.approx(row, abs=0.05)
    assert float(found[1]) - 50 == pytest.approx(column, abs=0.05)


@pytest.mark.parametrize("off_nadir", [45.0, 60.0])
def test_forty_meters_of_height_shift_the_view(off_nadir: float) -> None:
    """Heights above the sea instead of the ellipsoid would do that: 69 m at 60 degrees slant."""
    gimbal = 90 - math.degrees(
        math.asin(EQUATOR / (EQUATOR + HEIGHT) * math.sin(math.radians(off_nadir)))
    )
    middle = np.array([47.5], np.float32), np.array([79.5], np.float32)
    low, high = (
        ground_at(trace(view(gimbal), level_ground(height, ahead(90 - gimbal))), *middle)
        for height in (0.0, 40.0)
    )
    shift = float(low.east[0] - high.east[0]) * math.radians(1) * EQUATOR
    assert shift == pytest.approx(40 * math.tan(math.radians(off_nadir)), abs=1.5)


@pytest.mark.parametrize("off_nadir", [45.0, 60.0])
def test_a_narrow_ridge_appears_where_it_does_by_hand(off_nadir: float) -> None:
    """A ridge of 400 m stands across the track, one point of the terrain wide.

    Seen from the west, its crest hides the plain behind it for 400 m x tan(slant) less the cell
    that it takes to fall. The heights along the middle column have to jump there.
    """
    slant = math.radians(off_nadir)
    gimbal = 90 - math.degrees(math.asin(EQUATOR / (EQUATOR + HEIGHT) * math.sin(slant)))
    ground = level_ground(0, ahead(90 - gimbal), 2400, CELL)
    heights = ground.heights.copy()
    heights[:, 1200] = 400
    ridge = Terrain(
        south=ground.south,
        west=ground.west,
        row_spacing=ground.row_spacing,
        column_spacing=ground.column_spacing,
        heights=heights,
    )
    eye = view(gimbal, optics=Optics(height=96, width=40, focal_length=Pixels(20_000)))
    rows = np.linspace(0, 95, 1901, dtype=np.float32)
    seen = ground_at(trace(eye, ridge), rows, np.full(1901, 19.5, np.float32))
    east = seen.east * math.radians(1) * EQUATOR
    crest = 1200 * CELL * math.radians(1) * EQUATOR
    jump = int(np.argmin(np.diff(east)))
    assert float(seen.heights.max()) == pytest.approx(400, abs=4)
    assert float(east[jump + 1]) == pytest.approx(crest, abs=4)
    assert float(east[jump]) == pytest.approx(crest + 400 * math.tan(slant), abs=8)


def test_only_ground_behind_a_ridge_needs_lines_of_its_own() -> None:
    """On a slope, a few lines of sight are enough for all. Behind a wall, they are not."""
    eye = view(45)
    slope = level_ground(0, ahead(45), 400, 1 / 100)
    rising = np.arange(400, dtype=np.float32)
    even = trace(eye, dataclasses.replace(slope, heights=np.tile(rising * 20, (400, 1))))
    assert not even.is_broken.any()
    wall = np.zeros((400, 400), dtype=np.float32)
    wall[:, 200] = 2000
    torn = trace(eye, dataclasses.replace(slope, heights=wall)).is_broken
    assert torn.any(axis=0).all()
    assert torn.mean() < 0.5


@pytest.mark.parametrize("gimbal", [90, 45, 32])
def test_hills_are_found_within_a_pixel_on_the_ground(gimbal: float) -> None:
    """All but 1 in 100, even on slopes of 58 degrees. Some on a ridge are further off."""
    eye = view(gimbal, optics=Optics(height=96, width=160, focal_length=Pixels(29_000)))
    ground = level_ground(0, ahead(90 - gimbal), 400, 1 / 1200)
    north, east = np.meshgrid(*[np.arange(400) / 1200] * 2, indexing="ij")
    hills = 600 * np.sin(north * 300) * np.cos(east * 200) + 900
    traced = trace(eye, dataclasses.replace(ground, heights=hills.astype(np.float32)))
    everything = np.meshgrid(*[np.arange(n, dtype=np.float32) for n in (96, 160)], indexing="ij")
    exact = dataclasses.replace(traced, is_broken=np.ones_like(traced.is_broken))
    found, true = ground_at(traced, *everything), ground_at(exact, *everything)
    away = np.hypot(found.north - true.north, found.east - true.east)
    pixel = np.median(np.hypot(np.diff(true.north, axis=0), np.diff(true.east, axis=0)))
    assert np.percentile(away, 99) < pixel


def test_terrain_around_the_whole_earth_may_begin_within_the_view() -> None:
    """Longitudes jump there, and places on both sides of the jump are still right."""
    ground = Terrain(
        south=Degrees(-5),
        west=Degrees(-180),
        row_spacing=Degrees(0.05),
        column_spacing=Degrees(0.05),
        heights=np.zeros((201, 7211), dtype=np.float32),
    )
    seen = ground_at(
        trace(view(90, above=(0, 179.99)), ground),
        np.full(160, 47.5, dtype=np.float32),
        np.arange(160, dtype=np.float32),
    )
    assert np.ptp(seen.east) < 1
    assert np.allclose(seen.east, 359.99, atol=1)


def test_a_view_past_the_earth_is_refused() -> None:
    """At the stow, the cameras face the front and see no ground."""
    with pytest.raises(UnpreparedGroundError, match="passes the Earth by"):
        trace(view(5), level_ground(0, 0))


def test_a_view_beyond_the_terrain_is_refused() -> None:
    """Only prepared ground may be shown."""
    with pytest.raises(UnpreparedGroundError, match="cells"):
        trace(view(60), level_ground(0, 0))


@pytest.mark.parametrize(("row", "column"), [(-8.1, 5), (104.1, 5), (5, -8.1), (5, 168.1)])
def test_points_far_outside_the_image_are_refused(row: float, column: float) -> None:
    """Eight pixels around it are enough to blur its edges."""
    traced = trace(view(90), level_ground(0, 0))
    with pytest.raises(ValueError, match="outside the image"):
        ground_at(traced, np.array([row], np.float32), np.array([column], np.float32))
