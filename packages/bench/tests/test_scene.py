"""Tests of what the simulated scene looks like, with positions worked out by hand (SIM-001).

`OVER_EQUATOR` is a station 417 km above longitude 0, flying to the north-east. `PLACES` lie on sea
level at an angle off its nadir, towards ram or starboard. One group of 2 x 2 samples of the color
camera is one pixel of `WIDE`, so 1 degree is about 253 pixels in the middle of its image.

`OVER_30_EAST` and its cases were worked out by someone else, with other numbers.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.bench.world.scene import (
    COLORS,
    Directions,
    Optics,
    Scene,
    TruePlume,
    appears_at,
    brightness,
    lines_of_sight,
)
from pact.common.contracts.images import ImagePixels
from pact.common.contracts.orbit import Attitude, Position, StationState, Velocity
from pact.common.contracts.units import Meters, MetersPerSecond, Pixels, Radians, Seconds


def place(x: float, y: float, z: float) -> Position:
    return Position(x=Meters(x), y=Meters(y), z=Meters(z))


def degrees(value: float) -> Radians:
    return Radians(math.radians(value))


def station(
    position: Position, velocity: tuple[float, float, float], turned: tuple[float, ...] = (0, 0, 0)
) -> StationState:
    yaw, pitch, roll = (degrees(angle) for angle in turned)
    x, y, z = (MetersPerSecond(part) for part in velocity)
    return StationState(
        valid_at=Seconds(0.0),
        position=position,
        velocity=Velocity(x=x, y=y, z=z),
        attitude=Attitude(yaw=yaw, pitch=pitch, roll=roll),
    )


OVER_EQUATOR = station(place(6_795_137, 0, 0), (0, 4500, 6000))
OVER_30_EAST = station(place(6_795_137, 0, 0), (0, 5416.438, 5416.438))
WIDE = Optics(height=1080, width=2048, focal_length=Pixels(1 / 0.000069))
OTHER = Optics(height=1000, width=2000, focal_length=Pixels(10_000.0))
SMALL = Optics(height=54, width=102, focal_length=Pixels(1 / 0.00138))
NADIR = place(6_378_137, 0, 0)
RAM_1 = place(6_378_132.829, 4_367.301, 5_823.068)
STARBOARD_1 = place(6_378_132.837, 5_823.068, -4_367.301)
RAM_30 = place(6_373_469.071, 146_070.055, 194_760.074)
RAM_31 = place(6_373_071.467, 152_161.534, 202_882.046)
RAM_45 = place(6_363_448.164, 259_013.302, 345_351.069)
LOOK_OF_SEED_7 = [
    [26, 57, 25, 14, 80, 16, 20, 19],
    [14, 19, 59, 10, 15, 80, 26, 21],
    [20, 15, 12, 67, 17, 18, 22, 21],
    [26, 21, 18, 16, 16, 19, 11, 80],
    [12, 10, 11, 16, 14, 14, 12, 13],
    [12, 16, 13, 16, 11, 11, 9, 80],
]
EMPTY = Scene(plumes=(), cloud_cover=0.0, seed=1)


@pytest.mark.parametrize(
    ("spot", "gimbal", "turned", "expected"),
    [
        (NADIR, 0, (0, 0, 0), (540, 1024)),
        (RAM_1, 0, (0, 0, 0), (287.028, 1024)),
        (STARBOARD_1, 0, (0, 0, 0), (540, 1276.972)),
        (RAM_30, 30, (0, 0, 0), (540, 1024)),
        (RAM_31, 30, (0, 0, 0), (287.028, 1024)),
        (RAM_45, 45, (0, 0, 0), (540, 1024)),
        (RAM_45, 45, (1, 0, 0), (541.104, 845.135)),
        (RAM_45, 45, (0, 1, 0), (792.972, 1024)),
        (RAM_45, 45, (0, 0, 1), (538.896, 1202.865)),
        (RAM_45, 45, (2, 1, 3), (800.467, 1212.497)),
    ],
)
def test_places_appear_where_a_calculation_by_hand_puts_them(
    spot: Position, gimbal: float, turned: tuple[float, ...], expected: tuple[float, float]
) -> None:
    state = station(OVER_EQUATOR.position, (0, 4500, 6000), turned)
    assert appears_at(spot, state, degrees(gimbal), WIDE) == pytest.approx(expected, abs=0.002)


@pytest.mark.parametrize(
    ("spot", "expected"),
    [
        (place(6_378_117.64, 11_131.93, 11_057.42), (123.753, 1001.263)),
        (place(6_378_117.64, 11_131.93, -11_057.42), (498.737, 1376.247)),
        (place(6_378_117.64, -11_131.93, -11_057.42), (876.247, 998.737)),
    ],
)
def test_they_do_so_for_another_orbit_and_camera(
    spot: Position, expected: tuple[float, float]
) -> None:
    assert appears_at(spot, OVER_30_EAST, degrees(0), OTHER) == pytest.approx(expected, abs=0.002)


@pytest.mark.parametrize(("spot", "gimbal"), [(RAM_1, 4), (RAM_30, 0), (NADIR, 90)])
def test_a_place_outside_the_image_does_not_appear(spot: Position, gimbal: float) -> None:
    assert appears_at(spot, OVER_EQUATOR, degrees(gimbal), WIDE) is None


def test_the_gimbal_may_rest_slightly_beyond_nadir() -> None:
    seen = appears_at(RAM_1, OVER_EQUATOR, degrees(-0.5), WIDE)
    assert seen == pytest.approx((540 - math.tan(degrees(1.5)) / 0.000069, 1024), abs=0.01)


def test_a_place_to_the_side_of_the_image_does_not_appear() -> None:
    narrow = replace(WIDE, width=500)
    assert appears_at(STARBOARD_1, OVER_EQUATOR, degrees(0), narrow) is None
    assert appears_at(NADIR, OVER_EQUATOR, degrees(0), narrow) == (540, 250)


def test_the_earth_hides_what_lies_behind_it() -> None:
    behind = place(-6_378_137, 0, 0)
    assert appears_at(behind, OVER_EQUATOR, degrees(0), WIDE) is None
    beyond_the_horizon = place(
        6_378_137 * math.cos(math.radians(21)),
        6_378_137 * math.sin(math.radians(21)) * 0.6,
        6_356_752 * math.sin(math.radians(21)) * 0.8,
    )
    straight_at_it = degrees(69.9)
    assert appears_at(beyond_the_horizon, OVER_EQUATOR, straight_at_it, WIDE) is None


def look(scene: Scene, gimbal: float = 0, moment: float = 0, optics: Optics = SMALL) -> ImagePixels:
    lines = lines_of_sight(OVER_EQUATOR, degrees(gimbal), optics, degrees(0), range(optics.height))
    return brightness(scene, OVER_EQUATOR.position, lines, Seconds(moment))


def parts(value: Position) -> Directions:
    return np.array([float(value.x), float(value.y), float(value.z)])


def seen_from(eye: Position, spot: Position, scene: Scene = EMPTY) -> list[float]:
    """Look at one spot, and round what is seen."""
    line = (parts(spot) - parts(eye))[None, :]
    return [round(float(part), 3) for part in brightness(scene, eye, line, Seconds(150.0))[0]]


def meets_sea_level(state: StationState, direction: Directions) -> Position:
    squeeze = np.array([1, 1, 6_378_137 / 6_356_752.314245])
    start, course = parts(state.position) * squeeze, direction * squeeze
    a, b = course @ course, start @ course
    reach = (-b - math.sqrt(b * b - a * (start @ start - 6_378_137**2))) / a
    return place(*(parts(state.position) + reach * direction))


@given(
    row=st.integers(0, 53),
    column=st.integers(0, 101),
    gimbal=st.floats(-0.5, 60),
    turned=st.tuples(st.floats(-5, 5), st.floats(-5, 5), st.floats(-5, 5)),
)
def test_each_pixel_looks_at_the_place_that_appears_at_its_center(
    row: int, column: int, gimbal: float, turned: tuple[float, ...]
) -> None:
    state = station(OVER_EQUATOR.position, (0, 4500, 6000), turned)
    lines = lines_of_sight(state, degrees(gimbal), SMALL, degrees(0), range(row, row + 1))
    assert lines.shape == (1, 102, 3)
    spot = meets_sea_level(state, lines[0, column])
    assert appears_at(spot, state, degrees(gimbal), SMALL) == pytest.approx(
        (row + 0.5, column + 0.5), abs=1e-4
    )


def test_a_camera_mounted_clockwise_sees_ram_further_to_the_left() -> None:
    upright, tilted = (
        lines_of_sight(OVER_EQUATOR, degrees(0), SMALL, degrees(angle), range(54))
        for angle in (0, 10)
    )
    ram = np.array([0, 0.6, 0.8])
    assert int(np.argmax((upright @ ram)[:, 51])) == 0
    assert np.unravel_index(np.argmax(tilted @ ram), (54, 102)) == (0, 0)


def test_climbing_does_not_change_the_view() -> None:
    climbing = station(OVER_EQUATOR.position, (300, 4500, 6000))
    seen = appears_at(RAM_31, climbing, degrees(30), WIDE)
    assert seen == pytest.approx((287.028, 1024), abs=0.002)


@pytest.mark.parametrize("way", [-1, 1])
@pytest.mark.parametrize(("elevation", "count"), [(-0.05, 0), (0.05, 1)])
def test_the_horizon_is_that_of_a_flattened_earth(way: int, elevation: float, count: int) -> None:
    up = np.array([math.sqrt(0.5), 0, math.sqrt(0.5)])
    squeeze = (6_356_752.314245 / 6_378_137) ** 2
    ground = 6_378_137 / math.sqrt(0.5 + 0.5 * squeeze) * up * np.array([1, 0, squeeze])
    north = np.array([-up[2], 0, up[0]])
    ray = way * north * math.cos(degrees(elevation)) + up * math.sin(degrees(elevation))
    eye = ground + 2_300_000 * ray
    state = station(place(*eye), (float(-ray[0]), 0, float(-ray[2])))
    off_nadir = Radians(math.acos(float(ray @ eye) / float(np.linalg.norm(eye))))
    seen = appears_at(place(*ground), state, off_nadir, WIDE)
    assert [seen is not None] == [count == 1]


PLUME = TruePlume(
    source=RAM_30,
    starts_at=Seconds(100.0),
    ends_at=Seconds(200.0),
    length=Meters(12_000.0),
    heading=degrees(0),
    contrast=1.0,
)
SMOKING = replace(EMPTY, plumes=(PLUME,))


def pixel(spot: Position, optics: Optics) -> tuple[int, int]:
    seen = appears_at(spot, OVER_EQUATOR, degrees(30), optics)
    assert seen is not None
    return int(float(seen[0])), int(float(seen[1]))


def beside(source: Position, north: float, east: float = 0) -> Position:
    """Go some meters along level ground, from a place close to the equator."""
    start = parts(source)
    up = start / float(np.linalg.norm(start))
    eastward = np.array([-start[1], start[0], 0]) / math.hypot(start[0], start[1])
    return place(*(start + north * np.cross(up, eastward) + east * eastward))


@pytest.mark.parametrize("height", [0, 3_000])
def test_a_plume_is_drawn_from_its_source_downwind(height: float) -> None:
    source = place(*(parts(RAM_30) * (1 + height / 6_378_137)))
    optics = Optics(height=270, width=510, focal_length=Pixels(1 / 0.000276))
    plume = replace(PLUME, source=source)
    drawn = look(replace(EMPTY, plumes=(plume,)), 30, 150, optics) - look(EMPTY, 30, 150, optics)
    mask = drawn.sum(axis=-1) > 0.3
    before, inside, after = (
        pixel(beside(source, distance), optics) for distance in (-1_500, 3_000, 13_000)
    )
    assert [bool(mask[spot]) for spot in (before, inside, after)] == [False, True, False]
    rows, columns = np.nonzero(mask)
    assert after[0] < rows.min()
    assert rows.max() < before[0]
    assert np.ptp(columns) < np.ptp(rows)


def test_a_plume_widens_and_fades_downwind() -> None:
    eye, bare = OVER_EQUATOR.position, replace(PLUME, heading=degrees(90))

    def cover(downwind: float, sideways: float) -> float:
        spot = beside(RAM_30, -sideways, downwind)
        ground, seen = (seen_from(eye, spot, scene)[0] for scene in (EMPTY, eastward))
        return (seen - ground) / (0.78 - ground)

    eastward = replace(EMPTY, plumes=(bare,))
    assert cover(1, 0) == pytest.approx(1, abs=0.01)
    assert cover(1, 120) == pytest.approx(math.exp(-1), abs=0.01)
    assert cover(6_000, 0) == pytest.approx(math.sqrt(0.5), abs=0.01)
    assert cover(6_000, 900) == pytest.approx(math.sqrt(0.5) * math.exp(-1), abs=0.01)
    assert cover(6_000, -900) == pytest.approx(math.sqrt(0.5) * math.exp(-1), abs=0.01)
    assert cover(-10, 0) == pytest.approx(0, abs=0.01)


@pytest.mark.parametrize("moment", [99.9, 200])
def test_a_plume_is_gone_before_and_after_its_time(moment: float) -> None:
    assert np.array_equal(look(SMOKING, 30, moment), look(EMPTY, 30))


@pytest.mark.parametrize("moment", [100, 199.9])
def test_a_plume_is_there_in_its_time(moment: float) -> None:
    assert not np.array_equal(look(SMOKING, 30, moment), look(EMPTY, 30))


@given(contrast=st.floats(-1, 1).filter(lambda value: abs(value) > 0.05))
def test_steam_is_brighter_than_the_ground_and_smoke_darker(contrast: float) -> None:
    scene = replace(EMPTY, plumes=(replace(PLUME, contrast=contrast),))
    spot = beside(RAM_30, 500)
    ground, seen = (seen_from(OVER_EQUATOR.position, spot, one) for one in (EMPTY, scene))
    assert all((new - old) * contrast > 0 for old, new in zip(ground, seen, strict=True))


def test_a_plume_on_the_far_side_of_the_earth_is_not_seen_through_it() -> None:
    far = replace(PLUME, source=place(-6_378_137, 1_000, 0), length=Meters(1e7))
    assert np.array_equal(look(replace(EMPTY, plumes=(far,)), 0, 150), look(EMPTY))


@given(seed=st.integers(0, 2**31), cover=st.floats(0, 1))
def test_clouds_hide_their_share_of_the_ground(seed: int, cover: float) -> None:
    seen = look(Scene(plumes=(), cloud_cover=cover, seed=seed))
    assert seen.shape == (54, 102, len(COLORS))
    assert float((seen[..., 0] > 0.7).mean()) == pytest.approx(cover, abs=0.15)


def test_clouds_hide_plumes() -> None:
    overcast = replace(EMPTY, cloud_cover=1.0)
    assert np.array_equal(look(replace(overcast, plumes=(PLUME,)), 30, 150), look(overcast, 30))


def test_a_cloud_is_2500_meters_wide() -> None:
    cloudy = replace(EMPTY, cloud_cover=0.5)
    above = place(6_795_137, 0, 0)
    seen = [
        seen_from(above, beside(NADIR, 1_250, 2_500 * cell + offset), cloudy)[0] > 0.7
        for cell in range(12)
        for offset in (50, 1_250, 2_450)
    ]
    assert seen[::3] == seen[1::3] == seen[2::3]
    assert len(set(seen)) == 2


def test_the_look_of_a_seed_never_changes() -> None:
    scene = Scene(plumes=(replace(PLUME, length=Meters(60_000.0)),), cloud_cover=0.15, seed=7)
    coarse = Optics(height=6, width=8, focal_length=Pixels(1 / 0.0138))
    seen = look(scene, 30, 150, coarse)[..., 0]
    assert np.rint(100 * seen).astype(int).tolist() == LOOK_OF_SEED_7


@given(gimbal=st.floats(0, 50), column=st.integers(0, 101))
def test_a_place_looks_the_same_from_everywhere(gimbal: float, column: int) -> None:
    lines = lines_of_sight(OVER_EQUATOR, degrees(gimbal), SMALL, degrees(0), range(20, 21))
    spot = meets_sea_level(OVER_EQUATOR, lines[0, column])
    straight_above = place(*(parts(spot) * 1.05))
    assert seen_from(OVER_EQUATOR.position, spot) == pytest.approx(
        seen_from(straight_above, spot), abs=0.002
    )


def test_the_ground_varies_smoothly_between_dark_and_bright() -> None:
    row = np.concatenate([look(replace(EMPTY, seed=seed))[27] for seed in range(20)])
    for color, (darkest, brightest) in enumerate(
        ((0.07, 0.26), (0.11, 0.21), (0.08, 0.16), (0.13, 0.36))
    ):
        assert row[:, color].min() == pytest.approx(darkest, abs=0.02)
        assert row[:, color].max() == pytest.approx(brightest, abs=0.02)
    assert np.abs(np.diff(look(EMPTY), axis=1)).max() < 0.1


def test_the_sky_is_dark_when_the_cameras_are_stowed() -> None:
    assert not look(replace(EMPTY, cloud_cover=0.5), 90.5).any()
    horizon = look(EMPTY, 69.8)
    assert not horizon[0].any()
    assert horizon[-1].all()
