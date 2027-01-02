"""Tests of plumes over the ground, against light put together by hand for one pixel at a time."""

import copy
import math
from functools import cache
from itertools import product
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.world import plumed_earth as plumed_earth_module
from pact.bench.world.air import (
    LEVEL_STEP,
    NARROW_BANDS,
    AirCondition,
    SkyAngles,
    air_above,
    air_tables,
    sun_at,
)
from pact.bench.world.earth import ClearEarth
from pact.bench.world.ground import Ground
from pact.bench.world.layers import LayerLight, Particles, layer_light, layer_tables
from pact.bench.world.orbit import ExperimentState
from pact.bench.world.plumed_earth import (
    LONGEST_PLUME,
    WIDENING,
    PlumedEarth,
    SimulatedPlume,
    _blocks,
    _ground_below,
    _is_near,
    _seen,
)
from pact.bench.world.puffs import KINDS, Puffs, PuffSource, puffs_at
from pact.bench.world.rise import Outlet, most_vapor
from pact.bench.world.scene import Emission, Optics, Origin, TruePlume, TrueView
from pact.bench.world.sightlines import (
    compass,
    earth_places,
    geodetic,
    places_at,
)
from pact.bench.world.terrain import METERS_PER_DEGREE, Terrain
from pact.bench.world.weather import WeatherRecord, read_weather
from pact.common.contracts.images import Band
from pact.common.contracts.orbit import Attitude, Position, StationState, Velocity
from pact.common.contracts.units import (
    Celsius,
    Degrees,
    Meters,
    MetersPerSecond,
    Pixels,
    Radians,
    Seconds,
)

LAND = Path(__file__).parent / "land"
CLEAR = AirCondition(haze=0.16, vapor=Meters(0.01))
TEN_O_CLOCK = {"summer": 1_781_949_600, "winter": 1_770_717_600}
NORTH, EAST = 50.66, 7.2
FLOOR = 61.0
OPTICS = Optics(height=60, width=90, focal_length=Pixels(8000))

type Values = NDArray[np.float64]


def land(heights: Values) -> ClearEarth:
    """Color land of any height evenly, 2 degrees to every side of the stacks."""
    size = heights.shape[0]
    terrain = Terrain(
        south=Degrees(NORTH - 2),
        west=Degrees(EAST - 3),
        row_spacing=Degrees(4 / (size - 1)),
        column_spacing=Degrees(6 / (size - 1)),
        heights=heights.astype(np.float32),
    )
    ground = Ground(
        south=Degrees(NORTH - 3),
        west=Degrees(EAST - 4),
        row_spacing=Degrees(1),
        column_spacing=Degrees(1),
        shares=np.tile(np.array([500, 800, 700, 3000, 2000, 1000], dtype=np.uint16), (7, 9, 1)),
        zenith=Degrees(30),
    )
    return ClearEarth(terrain, ground, CLEAR, MetersPerSecond(4))


def _fresh(earth: ClearEarth) -> ClearEarth:
    """Copy a cached ClearEarth with an empty view-lighting cache so fault runs leave no state."""
    copied = copy.copy(earth)
    copied._lightings = {}
    return copied


@cache
def _flat() -> ClearEarth:
    """Land as high as the ground in the record of the weather."""
    return land(np.full((3, 3), FLOOR))


def flat() -> ClearEarth:
    """Land as high as the ground in the record of the weather, with a clean lighting cache."""
    return _fresh(_flat())


@cache
def weather(season: str) -> WeatherRecord:
    """Read two hours of real weather."""
    return read_weather((LAND / f"{season}.csv").read_text(encoding="utf-8"))


@cache
def plume(
    name: str, season: str, seed: int = 1, north: float = 0, east: float = 0
) -> SimulatedPlume:
    """Let a stack or a cooling tower stand some meters from the middle of the land."""
    wet = name == "steam"
    latitude = NORTH + north / METERS_PER_DEGREE
    longitude = EAST + east / METERS_PER_DEGREE / math.cos(math.radians(latitude))
    height = FLOOR + 150
    x, y, z = map(
        Meters,
        earth_places(np.array([latitude]), np.array([longitude]), np.array([height]))[0].tolist(),
    )
    vapor = float(most_vapor(np.array([305.0]), np.array([99_000.0]))[0])
    outlet = Outlet(
        height=Meters(height),
        radius=Meters(27 if wet else 4),
        speed=MetersPerSecond(4 if wet else 12),
        temperature=Celsius(31.85 if wet else 120),
        water=vapor + 0.001 if wet else 0.01,
    )
    flows = {Particles.SOOT: 200.0, Particles.DUST: 900.0} if name == "soot" else {}
    return SimulatedPlume(
        truth=TruePlume(
            name=f"{name} {seed}",
            source=Position(x=x, y=y, z=z),
            origin=Origin.INDUSTRY,
            emissions=(Emission.STEAM if wet else Emission.SMOKE,),
        ),
        source=PuffSource(
            outlet=outlet,
            ground=Meters(FLOOR),
            flows={Particles.SMOKE: 2000.0} if name == "smoke" else flows,
            weather=weather(season),
            seed=seed,
        ),
    )


def above(latitude: float, longitude: float, gimbal: float, moment: float) -> TrueView:
    """Fly east over a place."""
    below = np.array([latitude]), np.array([longitude])
    x, y, z = map(Meters, earth_places(*below, np.array([415_000.0]))[0].tolist())
    ways = [MetersPerSecond(7660 * one) for one in compass(*below)[0, 0].tolist()]
    level = Attitude(w=1, x=0, y=0, z=0)
    station = StationState(
        valid_at=Seconds(moment),
        position=Position(x=x, y=y, z=z),
        velocity=Velocity(x=ways[0], y=ways[1], z=ways[2]),
        attitude=level,
    )
    return TrueView(
        experiment=ExperimentState(station=station, attitude=level),
        gimbal_angle=Radians(math.radians(gimbal)),
        optics=OPTICS,
    )


@cache
def looking(gimbal: float, season: str, minute: float = 30) -> TrueView:
    """Fly where the cameras look at the middle of the land."""
    north, east, moment = NORTH, EAST, TEN_O_CLOCK[season] + 60 * minute
    middle = np.array([(OPTICS.height - 1) / 2]), np.array([(OPTICS.width - 1) / 2])
    for _ in range(8):
        seen = places_at(above(north, east, gimbal, moment), *middle, Meters(FLOOR))[0]
        x, y, z = map(Meters, seen.tolist())
        found = geodetic(Position(x=x, y=y, z=z))
        north, east = north + NORTH - float(found[0]), east + EAST - float(found[1])
    return above(north, east, gimbal, moment)


def crossed(
    puffs: Puffs, home: SimulatedPlume, starts: Values, ways: Values, amounts: Values
) -> Values:
    """Add up what some lines cross, with the formula of the bell curve in space.

    `starts` are places on the axes of the Earth, and `ways` the directions from there: one for
    each place, or one for all. `amounts` has one row for each puff.
    """
    away, axes = starts[:, None] - placed(puffs, home), axes_at(home)
    ways = np.atleast_2d(ways) @ axes.T
    away = away @ axes.T
    bends = np.linalg.inv(puffs.shapes)
    turned = np.matmul(ways, bends).swapaxes(0, 1)
    along = np.sum(turned * ways[:, None], axis=-1)
    side = np.sum(away * turned, axis=-1)
    bent = np.matmul(away.swapaxes(0, 1), bends).swapaxes(0, 1)
    reach = np.sum(bent * away, axis=-1) - side**2 / along
    sizes = 2 * np.pi * np.sqrt(along / np.linalg.det(bends))
    total: Values = (np.exp(-reach / 2) / sizes) @ amounts
    return total


def crossed_by_sunlight(
    pairs: list[tuple[Puffs, SimulatedPlume]], places: Values, sun: Values
) -> Values:
    """Add up what the sunlight crosses in all plumes: each puff is a flat bell curve across it."""
    total = np.zeros((len(places), pairs[0][0].areas.shape[1]))
    for puffs, home in pairs:
        axes = axes_at(home)
        sides = np.linalg.svd((axes @ sun)[None])[2][1:] @ axes
        (wide, both), (_, high) = np.moveaxis(sides @ axes.T @ puffs.shapes @ axes @ sides.T, 0, -1)
        even, middles = wide * high - both**2, placed(puffs, home) @ sides.T
        spans = 5.0 * np.sqrt(np.column_stack([wide, high]))
        projected = places @ sides.T
        order = np.argsort(projected[:, 0])
        peaks = puffs.areas / (2 * np.pi * np.sqrt(even))[:, None]
        bends = np.column_stack([high, -2 * both, wide]) / (2 * even[:, None])
        for some in np.array_split(order, max(math.ceil(len(order) / 128), 1)):
            chunk = projected[some]
            low, high_corner = chunk.min(axis=0), chunk.max(axis=0)
            gaps = np.maximum(low - middles, middles - high_corner)
            near_mask = (gaps[:, 0] <= spans[:, 0]) & (gaps[:, 1] <= spans[:, 1])
            if not near_mask.any():
                continue
            mid = (low + high_corner) / 2
            down, across = (chunk - mid).T
            powers = np.array(
                [down * down, down * across, across * across, down, across, np.ones_like(down)]
            )
            away, aside = (middles[near_mask] - mid).T
            b0, b1, b2 = bends[near_mask].T
            factors = -np.array(
                [
                    b0,
                    b1,
                    b2,
                    -2 * b0 * away - b1 * aside,
                    -2 * b2 * aside - b1 * away,
                    b0 * away**2 + b1 * away * aside + b2 * aside**2,
                ]
            )
            total[some] += np.exp(powers.T @ factors) @ peaks[near_mask]
    return total


def axes_at(home: SimulatedPlume) -> Values:
    """Find east, north and up at the outlet."""
    return compass(*(np.array(float(one)) for one in geodetic(home.truth.source)))


def placed(puffs: Puffs, home: SimulatedPlume) -> Values:
    """Put the middle of each puff on the axes of the Earth."""
    north, east = (float(one) for one in geodetic(home.truth.source))
    shrink = METERS_PER_DEGREE * math.cos(math.radians(north))
    return earth_places(
        north + puffs.centers[:, 1] / METERS_PER_DEGREE,
        east + puffs.centers[:, 0] / shrink,
        puffs.centers[:, 2],
    )


def mixed(
    depths: Values, band: Band, angles: SkyAngles, cosines: Values
) -> dict[Particles, LayerLight]:
    """Look up each kind of particles as if it filled the whole plume."""
    total = depths.sum(axis=1) * cosines
    active = np.flatnonzero(total > 0)
    rows, bands = len(total), len(NARROW_BANDS[band])
    sub_angles = SkyAngles(
        zeniths=angles.zeniths[active],
        views=angles.views[active],
        azimuths=angles.azimuths[active],
    )
    found: dict[Particles, LayerLight] = {}
    for idx, kind in enumerate(KINDS):
        zeros = np.zeros((rows, bands))
        ones = np.ones((rows, bands))
        if not active.size or not depths[active, idx].any():
            found[kind] = LayerLight(
                reflections=zeros,
                directs=ones,
                totals=ones,
                sun_directs=ones,
                sun_totals=ones,
                returns=zeros,
            )
            continue
        sub = layer_light(layer_tables()[kind], band, sub_angles, total[active])
        reflections, returns = zeros.copy(), zeros.copy()
        directs, totals = ones.copy(), ones.copy()
        sun_directs, sun_totals = ones.copy(), ones.copy()
        reflections[active], returns[active] = sub.reflections, sub.returns
        directs[active], totals[active] = sub.directs, sub.totals
        sun_directs[active], sun_totals[active] = sub.sun_directs, sub.sun_totals
        found[kind] = LayerLight(
            reflections=reflections,
            directs=directs,
            totals=totals,
            sun_directs=sun_directs,
            sun_totals=sun_totals,
            returns=returns,
        )
    return found


def shared(each: dict[Particles, Values], depths: Values) -> Values:
    """Let every kind of particles count by its share of the depth."""
    total = np.maximum(depths.sum(axis=1), 1e-30)
    return np.sum(
        [(depths[:, one] / total)[:, None] * values for one, values in enumerate(each.values())],
        axis=0,
    )


def near(puffs: Puffs) -> Puffs:
    """Leave out what neither the image nor a shadow in it can show."""
    some = np.hypot(puffs.centers[:, 0], puffs.centers[:, 1]) < 6000
    return Puffs(centers=puffs.centers[some], shapes=puffs.shapes[some], areas=puffs.areas[some])


def scattering(
    pairs: list[tuple[Puffs, SimulatedPlume]], band: Band, angles: SkyAngles, sun: Values
) -> list[tuple[Puffs, SimulatedPlume]]:
    """Let each puff scatter its share of the light that is scattered there, over a wider place.

    The share is the mean over nine places in the puff, across the sunlight.

    The areas then tell how much light arrives, with one column for each narrow band.
    """
    found = []
    high = math.cos(math.radians(float(angles.zeniths[0])))
    for puffs, home in pairs:
        centers, axes = placed(puffs, home), axes_at(home)
        across = np.eye(3) - np.outer(axes @ sun, axes @ sun)
        sizes, ways = np.linalg.eigh(across @ puffs.shapes @ across)
        ends = np.sqrt(3 * sizes[:, None, 1:]) * ways[:, :, 1:]
        here = SkyAngles(
            zeniths=np.full(len(centers), angles.zeniths[0]),
            views=np.full(len(centers), angles.views[0]),
            azimuths=np.full(len(centers), angles.azimuths[0]),
        )
        shares = np.zeros((len(centers), len(NARROW_BANDS[band])))
        for sides in product((-1, 0, 1), repeat=2):
            places = centers + (ends @ np.array(sides)) @ axes
            depths = crossed_by_sunlight(pairs, places, sun)
            each = mixed(depths, band, here, np.full(len(centers), high))
            scattered = {kind: one.sun_totals - one.sun_directs for kind, one in each.items()}
            weight = math.prod(2 / 3 if side == 0 else 1 / 6 for side in sides)
            shares += weight * shared(scattered, depths) / depths.sum(axis=1)[:, None]
        spread = WIDENING * (puffs.centers[:, 2] - FLOOR) / high
        wider = Puffs(
            centers=puffs.centers,
            shapes=puffs.shapes + spread[:, None, None] ** 2 * np.eye(3),
            areas=puffs.areas.sum(axis=1)[:, None] * shares,
        )
        found.append((wider, home))
    return found


def sight(view: TrueView) -> tuple[Values, Values]:
    """Find the ground behind every pixel, and the direction from there to the station."""
    rows, columns = pixels()
    spots = places_at(
        view, rows.ravel().astype(np.float64), columns.ravel().astype(np.float64), Meters(FLOOR)
    )
    station = view.experiment.station
    eye = np.array(
        [float(one) for one in (station.position.x, station.position.y, station.position.z)]
    )
    lines = eye - spots
    return spots, lines / np.linalg.norm(lines, axis=1)[:, None]


def by_hand(view: TrueView, band: Band, plumes: list[SimulatedPlume]) -> tuple[Values, Values]:
    """Put the light of every pixel together by itself. The second result is what the plumes stop.

    Only the light of the ground without plumes comes from the code, which has tests of its own.
    """
    rows, columns = pixels()
    earth = flat()
    parts = earth.parts(earth.lighting(view, band), band, rows.ravel(), columns.ravel())
    spots, lines = sight(view)
    station = view.experiment.station
    sun = sun_at(station.valid_at)
    up = compass(np.array([NORTH]), np.array([EAST]))[0]
    seen, high = lines @ up[2], float(up[2] @ sun.direction)
    level = (lines @ sun.direction - high * seen) / np.sqrt((1 - high**2) * (1 - seen**2))
    many = np.ones(len(spots))
    angles = SkyAngles(
        zeniths=math.degrees(math.acos(high)) * many,
        views=np.degrees(np.arccos(seen)),
        azimuths=np.degrees(np.arccos(np.clip(-level, -1, 1))),
    )
    pairs = [(near(puffs_at(one.source, station.valid_at)), one) for one in plumes]
    image = np.sum(
        [
            crossed(
                puffs,
                one,
                spots,
                lines,
                np.column_stack([puffs.areas, puffs.areas.sum(axis=1) * puffs.centers[:, 2]]),
            )
            for puffs, one in pairs
        ],
        axis=0,
    )
    dark = crossed_by_sunlight(pairs, spots, sun.direction)
    wider = scattering(pairs, band, angles, sun.direction)
    glow = crossed_by_sunlight(wider, spots, sun.direction)
    depths, heights = image[:, :-1], image[:, -1] / np.maximum(image[:, :-1].sum(axis=1), 1e-30)
    first = 0 if band is Band.VISIBLE else len(NARROW_BANDS[Band.VISIBLE])
    strengths = np.array(
        [layer_tables()[kind].strengths[first : first + len(NARROW_BANDS[band])] for kind in KINDS]
    )
    lit = mixed(depths, band, angles, seen)
    straight = np.exp(-dark @ strengths)
    below = parts.paths + parts.sunny * (straight + glow) + parts.others + parts.waves * straight
    air = air_above(air_tables(), band, CLEAR, angles)
    steps = np.maximum(heights, 0) / LEVEL_STEP
    low, each = steps.astype(int), np.arange(len(steps))

    def there(table: Values) -> Values:
        return (
            table[low, :, each] * (low + 1 - steps)[:, None]
            + table[low + 1, :, each] * (steps - low)[:, None]
        )

    path, white = there(air.paths), there(air.directs)
    added = (
        path
        + white * high * shared({kind: one.reflections for kind, one in lit.items()}, depths)
        + white
        * there(air.skies)
        * shared({kind: one.returns for kind, one in lit.items()}, depths)
    ) * float(sun.brightness)
    added += parts.nearby * shared(
        {kind: one.totals - one.directs for kind, one in lit.items()}, depths
    )
    through = np.exp(-depths @ strengths)
    light = added + (below - path * float(sun.brightness)) * through
    return np.where(depths.any(axis=1)[:, None], light, below), depths @ strengths


def pixels() -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """List the middle of every fifth pixel."""
    rows, columns = np.meshgrid(
        np.arange(0, OPTICS.height, 5, dtype=np.float32),
        np.arange(0, OPTICS.width, 5, dtype=np.float32),
        indexing="ij",
    )
    return rows, columns


KIND_OF_PLUME = st.sampled_from(["steam", "smoke", "soot"])
SEASONS = st.sampled_from(["summer", "winter"])
GIMBALS = st.sampled_from([90.0, 55.0, 42.0, 125.0])
BANDS = st.sampled_from(list(Band))
SEEDS = st.integers(0, 50)


def test_blocks_splits_large_shapes() -> None:
    """Blocks partition any shape into slices each fitting within PIXELS_AT_ONCE."""
    assert _blocks(()) == [()]
    one_d = _blocks((100_000,))
    assert one_d == [(slice(0, 50_000),), (slice(50_000, 100_000),)]
    two_d = _blocks((500, 500))
    assert two_d[0] == (slice(0, 223), slice(0, 223))
    covered = np.zeros((500, 500), dtype=np.int32)
    for block in two_d:
        covered[block] += 1
    assert (covered == 1).all()


def test_ground_below_interpolates_clamps_and_wraps() -> None:
    """Ground heights interpolate inside terrain, clamp outside, and wrap across the dateline."""
    rows, cols = np.meshgrid(
        np.arange(5, dtype=np.float32), np.arange(6, dtype=np.float32), indexing="ij"
    )
    terrain = Terrain(
        south=Degrees(10),
        west=Degrees(175),
        row_spacing=Degrees(1),
        column_spacing=Degrees(2),
        heights=(100 * rows + 17 * cols + 5).astype(np.float32),
    )
    north = np.array([12.5, 5.0, 20.0, 11.0, 11.0, 11.0, 11.0])
    east = np.array([178.0, 177.0, 177.0, 160.0, 195.0, -179.0, 181.0])
    found = _ground_below(terrain, north, east)
    expected = np.array(
        [
            100 * 2.5 + 17 * 1.5 + 5,
            100 * 0 + 17 * 1.0 + 5,
            100 * 4 + 17 * 1.0 + 5,
            100 * 1 + 17 * 0 + 5,
            100 * 1 + 17 * 5 + 5,
            100 * 1 + 17 * 3.0 + 5,
            100 * 1 + 17 * 3.0 + 5,
        ]
    )
    np.testing.assert_allclose(found, expected, rtol=1e-5, atol=1e-4)
    wide = Terrain(
        south=Degrees(0),
        west=Degrees(0),
        row_spacing=Degrees(1),
        column_spacing=Degrees(20),
        heights=np.tile(np.arange(11, dtype=np.float32) * 10, (3, 1)),
    )
    edge = _ground_below(wide, np.array([1.0, 1.0]), np.array([-85.0, -75.0]))
    np.testing.assert_allclose(edge, np.array([100.0, 0.0]), rtol=1e-5, atol=1e-4)


def test_seen_measures_partial_and_full_hill_occlusion() -> None:
    """Hills along the north or east sightline hide puffs proportionally to clearance / tall."""
    heights = np.zeros((21, 21), dtype=np.float32)
    heights[15, :] = 1000.0
    heights[:, 15] = 1000.0
    terrain = Terrain(
        south=Degrees(0),
        west=Degrees(0),
        row_spacing=Degrees(0.1),
        column_spacing=Degrees(0.1),
        heights=heights,
    )
    spots = np.array(
        [
            [1.0, 1.0, 1200.0],
            [1.0, 1.0, 200.0],
            [1.0, 1.0, 450.0],
            [1.0, 1.0, 450.0],
            [1.0, 1.0, 450.0],
        ]
    )
    ways = np.array(
        [
            [0.0, 0.001],
            [0.0, 0.001],
            [0.0, 0.001],
            [0.001, 0.0],
            [0.0, -0.001],
        ]
    )
    tall = np.array([100.0, 100.0, 200.0, 200.0, 200.0])
    seen = _seen(terrain, spots, ways, tall)
    assert seen[0] == pytest.approx(1.0)
    assert seen[1] == pytest.approx(0.0)
    assert 0.5 < seen[2] < 0.9
    assert seen[3] == pytest.approx(seen[2], abs=0.05)
    assert seen[4] == pytest.approx(1.0)


def test_is_near_skips_distant_and_behind_horizon_plumes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Distant plumes are skipped before puffs_at runs; ones within LONGEST_PLUME stay near."""
    view = looking(90.0, "summer")
    assert _is_near(plume("smoke", "summer", 1), view)
    assert _is_near(plume("smoke", "summer", 1, LONGEST_PLUME * 0.9, 0), view)
    assert _is_near(plume("smoke", "summer", 1, -LONGEST_PLUME * 0.9, 0), view)
    assert _is_near(plume("smoke", "summer", 1, 0, LONGEST_PLUME * 0.9), view)
    assert not _is_near(plume("smoke", "summer", 1, LONGEST_PLUME * 1.5, 0), view)
    assert not _is_near(plume("smoke", "summer", 1, -LONGEST_PLUME * 1.5, 0), view)
    assert not _is_near(plume("smoke", "summer", 1, 0, LONGEST_PLUME * 1.5), view)
    assert not _is_near(plume("smoke", "summer", 1, 0, -7_000_000), view)
    wide_view = TrueView(
        experiment=view.experiment,
        gimbal_angle=Radians(math.radians(30.0)),
        optics=Optics(height=10_000, width=10_000, focal_length=Pixels(100)),
    )
    past_horizon = plume("smoke", "summer", 1, 0, 2_800_000)
    assert not _is_near(past_horizon, wide_view)
    tall_view = TrueView(
        experiment=view.experiment,
        gimbal_angle=view.gimbal_angle,
        optics=Optics(height=600, width=900, focal_length=Pixels(8000)),
    )
    assert _is_near(plume("smoke", "summer", 1, -LONGEST_PLUME * 1.05, 0), tall_view)
    assert _is_near(plume("smoke", "summer", 1, 0, LONGEST_PLUME * 1.05), tall_view)
    tiny_focal = TrueView(
        experiment=view.experiment,
        gimbal_angle=view.gimbal_angle,
        optics=Optics(height=10, width=10, focal_length=Pixels(1)),
    )
    assert _is_near(plume("smoke", "summer", 1), tiny_focal)
    puffs_spy = Mock(wraps=plumed_earth_module.puffs_at)
    monkeypatch.setattr(plumed_earth_module, "puffs_at", puffs_spy)
    far = plume("smoke", "summer", 1, 200_000, 0)
    PlumedEarth(flat(), [far]).light(view, Band.VISIBLE, *pixels())
    assert puffs_spy.call_count == 0


def test_without_reuses_plumes_and_veils(monkeypatch: pytest.MonkeyPatch) -> None:
    """Taking a plume out of view keeps computed puffs and veils, and switching views resets."""
    puffs_spy = Mock(wraps=plumed_earth_module.puffs_at)
    veils_spy = Mock(wraps=plumed_earth_module.veils_over)
    monkeypatch.setattr(plumed_earth_module, "puffs_at", puffs_spy)
    monkeypatch.setattr(plumed_earth_module, "veils_over", veils_spy)
    plumes = [plume("smoke", "summer", 1), plume("soot", "summer", 2, 300, 400)]
    view = looking(90.0, "summer")
    scene = PlumedEarth(flat(), plumes)
    rows, columns = pixels()
    light = scene.light(view, Band.VISIBLE, rows, columns)
    gone = plumes[0].truth.name
    less = scene.without(gone)
    less_light = less.light(view, Band.VISIBLE, rows, columns)
    assert less_light.shape == light.shape
    assert not np.array_equal(less_light, light)
    assert [one.plume.name for one in less.truth(view, Band.VISIBLE, rows, columns)] == [
        plumes[1].truth.name
    ]
    assert puffs_spy.call_count == 2
    assert veils_spy.call_count == 1
    scene.light(looking(90.0, "summer", 40), Band.VISIBLE, rows[:2, :2], columns[:2, :2])
    again = scene.light(view, Band.VISIBLE, rows[:2, :2], columns[:2, :2])
    np.testing.assert_allclose(again, light[:2, :2], rtol=3e-3, atol=1e-12)
    with pytest.raises(KeyError, match="nobody"):
        scene.without("nobody")


def test_single_scene_matches_by_hand() -> None:
    """Fast deterministic check of PlumedEarth light and truth against by_hand."""
    plumes = [plume("steam", "winter", 1), plume("smoke", "winter", 2, 300, 400)]
    view = looking(55.0, "winter", 17.3)
    exact, stopped = by_hand(view, Band.VISIBLE, plumes)
    found = PlumedEarth(flat(), plumes).light(view, Band.VISIBLE, *pixels()).reshape(exact.shape)
    assert stopped.max() > 0.3
    off = np.abs(found / exact - 1)
    assert np.percentile(off, 99) < 0.003
    np.testing.assert_allclose(found.mean(axis=0), exact.mean(axis=0), rtol=0.0005, atol=1e-12)


@settings(max_examples=5, deadline=None)
@given(KIND_OF_PLUME, st.tuples(GIMBALS, SEASONS, st.sampled_from([0.0, 17.3, 60])), BANDS, SEEDS)
def test_light_adds_up(name: str, flight: tuple[float, str, float], band: Band, seed: int) -> None:
    """Over the whole image, and for most pixels by itself. Two plumes may overlap."""
    season = flight[1]
    plumes = [plume(name, season, seed), plume("smoke", season, seed + 1, 300, 400)]
    view = looking(*flight)
    exact, stopped = by_hand(view, band, plumes)
    found = PlumedEarth(flat(), plumes).light(view, band, *pixels()).reshape(exact.shape)
    assert stopped.max() > 0.3
    off = np.abs(found / exact - 1)
    assert np.percentile(off, 99) < 0.003
    assert found.mean(axis=0) == pytest.approx(exact.mean(axis=0), rel=0.0005)


@settings(max_examples=10, deadline=None)
@given(KIND_OF_PLUME, SEASONS, BANDS, GIMBALS, st.integers(0, 50))
def test_judges_know_how_much_of_each_plume_is_in_the_way(
    name: str, season: str, band: Band, gimbal: float, seed: int
) -> None:
    """In the middle of the range of light. The other plume has a line of its own."""
    plumes = [plume(name, season, seed), plume("smoke", season, seed + 1, 300, 400)]
    view = looking(gimbal, season)
    found = {
        one.plume.name: one for one in PlumedEarth(flat(), plumes).truth(view, band, *pixels())
    }
    strengths = [layer_tables()[kind].strengths[1 if band is Band.VISIBLE else 6] for kind in KINDS]
    for one in plumes:
        puffs = near(puffs_at(one.source, view.experiment.station.valid_at))
        depths = crossed(puffs, one, *sight(view), puffs.areas)
        middle = (depths @ strengths).reshape(pixels()[0].shape)
        if middle.max() < 0.01:
            continue
        truth = found[one.truth.name]
        assert truth.plume == one.truth
        np.testing.assert_allclose(truth.depth, middle, rtol=0.01, atol=0.002)
        assert truth.cloud_depth.shape == truth.depth.shape
        assert truth.cloud_depth.max() == 0


@settings(max_examples=5, deadline=None)
@given(KIND_OF_PLUME, SEASONS, BANDS, GIMBALS, st.integers(0, 50))
def test_a_plume_can_be_taken_out_of_view(
    name: str, season: str, band: Band, gimbal: float, seed: int
) -> None:
    """Its shadow stays. Where it is not in the way, the light stays.

    If most of a shadow lies out of view, its glow can make the rest of the image a bit lighter.
    """
    plumes = [plume(name, season, seed), plume("smoke", season, seed + 1, 300, 400)]
    gone, other = (one.truth.name for one in plumes)
    view, scene = looking(gimbal, season), PlumedEarth(flat(), plumes)
    light = scene.light(view, band, *pixels())
    less, none = scene.without(gone), scene.without(gone).without(other)
    depth = np.zeros_like(pixels()[0])
    for one in scene.truth(view, band, *pixels()):
        depth += one.depth * (one.plume.name == gone)
    changed = np.abs(less.light(view, band, *pixels()) / light - 1).max(axis=-1)
    assert changed[depth == 0].max() < 1e-3
    assert (changed[depth > 0.1] > 0).all()
    assert [one.plume.name for one in less.truth(view, band, *pixels())] == [other]
    assert none.truth(view, band, *pixels()) == ()
    clear = flat().light(view, band, *pixels())
    shadows = none.light(view, band, *pixels())
    assert shadows.mean() < 1.01 * clear.mean()
    assert (shadows <= clear * 1.15).all()
    assert shadows.min() < 0.99 * clear.min()
    with pytest.raises(KeyError, match="nobody"):
        scene.without("nobody")


@settings(max_examples=6, deadline=None)
@given(
    BANDS, GIMBALS, st.sampled_from([(150_000, 0), (0, 150_000), (-150_000, 0), (0, -7_000_000)])
)
def test_plumes_far_away_change_nothing(band: Band, gimbal: float, away: tuple[int, int]) -> None:
    """Beside the image, behind the cameras, or on the other side of the Earth."""
    view = looking(gimbal, "summer")
    far = plume("smoke", "summer", 1, *away)
    for scene in (PlumedEarth(flat(), []), PlumedEarth(flat(), [far])):
        light = scene.light(view, band, *pixels())
        assert np.array_equal(light, flat().light(view, band, *pixels()))
        assert scene.truth(view, band, *pixels()) == ()
    both = PlumedEarth(flat(), [far, plume("soot", "summer", 2)])
    alone = both.without(far.truth.name).light(view, band, *pixels())
    assert np.array_equal(alone, both.light(view, band, *pixels()))


@settings(max_examples=6, deadline=None)
@given(BANDS, GIMBALS, st.integers(0, 50), st.integers(1, 200))
def test_any_points_of_the_image_can_be_asked_for(
    band: Band, gimbal: float, seed: int, many: int
) -> None:
    """In any shape and order, each has the same light."""
    scene = PlumedEarth(flat(), [plume("smoke", "summer", seed)])
    view = looking(gimbal, "summer")
    rows, columns = pixels()
    image = scene.light(view, band, rows, columns).reshape(rows.size, -1)
    some = np.random.default_rng(seed).integers(0, rows.size, many)
    found = scene.light(view, band, rows.ravel()[some], columns.ravel()[some])
    np.testing.assert_allclose(found, image[some], rtol=3e-3, atol=1e-12)


@cache
def _ridge(height: float, away: float, width: float) -> ClearEarth:
    """Build a ClearEarth with a north-south wall east of the stacks."""
    size = 1601
    shrink = METERS_PER_DEGREE * math.cos(math.radians(NORTH))
    east = np.linspace(-3, 3, size) * shrink
    heights = FLOOR + height * np.clip(1.5 - np.abs(east - away) / width, 0, 1)
    return land(np.tile(heights, (size, 1)))


def ridge(height: float, away: float, width: float) -> ClearEarth:
    """Raise a wall from north to south, some meters east of the stacks."""
    return _fresh(_ridge(height, away, width))


@settings(max_examples=10, deadline=None)
@given(BANDS, st.integers(0, 50), st.sampled_from([4000.0, 5000.0]))
def test_hills_hide_what_lies_behind_them(band: Band, seed: int, height: float) -> None:
    """The station stands far in the east or in the west, and the wall stands east of the plume."""
    hill = ridge(height, 1500, 600)
    steam = plume("steam", "winter", seed)
    from_behind, from_before = (looking(gimbal, "winter") for gimbal in (125.0, 55.0))
    hidden, seen = (
        sum(
            float(one.depth.sum())
            for one in PlumedEarth(hill, [steam]).truth(view, band, *pixels())
        )
        for view in (from_behind, from_before)
    )
    open_land = PlumedEarth(flat(), [steam]).truth(from_before, band, *pixels())[0]
    assert hidden < 0.01 * seen
    assert seen == pytest.approx(float(open_land.depth.sum()), rel=0.02)


@cache
def _plateau(height: float) -> ClearEarth:
    """Build a ClearEarth with a plateau around the stack."""
    size = 801
    rows, columns = np.meshgrid(np.linspace(-2, 2, size), np.linspace(-3, 3, size), indexing="ij")
    near = np.hypot(rows, columns * math.cos(math.radians(NORTH))) * METERS_PER_DEGREE
    return land(FLOOR + height * np.clip((near - 1000) / 1000, 0, 1))


def plateau(height: float) -> ClearEarth:
    """Raise a plateau around the stack."""
    return _fresh(_plateau(height))


@settings(max_examples=10, deadline=None)
@given(st.sampled_from(["summer", "winter"]), st.integers(0, 50), st.sampled_from([0.0, 1000.0]))
def test_plumes_rise_over_hills(season: str, seed: int, height: float) -> None:
    """Above a plateau around the stack, smoke that was lower than it is seen all the same."""
    hills = plateau(height)
    view = looking(90.0, season)
    found, even = (
        PlumedEarth(earth, [plume("smoke", season, seed)]).truth(view, Band.VISIBLE, *pixels())[0]
        for earth in (hills, flat())
    )
    assert float(found.depth.sum()) == pytest.approx(float(even.depth.sum()), rel=0.03)


@settings(max_examples=5, deadline=None)
@given(BANDS, SEEDS, st.sampled_from([0.0, 17.3, 60.0]))
def test_all_light_that_steam_scatters_down_arrives(band: Band, seed: int, minute: float) -> None:
    """Summed over the ground, the glow is what an even layer would scatter at each place.

    Steam in summer is smaller than a pixel, so points half a pixel apart would miss much of it.
    """
    steam, view = plume("steam", "winter", seed), looking(90.0, "winter", minute)
    fine = np.arange(0, OPTICS.height, 0.5, dtype=np.float32) - 0.25
    wide = np.arange(0, OPTICS.width, 0.5, dtype=np.float32) - 0.25
    rows, columns = (one.ravel() for one in np.meshgrid(fine, wide, indexing="ij"))
    earth = flat()
    shadow = PlumedEarth(earth, [steam]).without(steam.truth.name)
    parts = earth.parts(earth.lighting(view, band), band, rows, columns)
    clear = parts.paths + parts.sunny + parts.others + parts.waves
    taken = (clear - shadow.light(view, band, rows, columns)) / (parts.sunny + parts.waves)
    sun = sun_at(view.experiment.station.valid_at).direction
    spots = places_at(view, rows.astype(np.float64), columns.astype(np.float64), Meters(FLOOR))
    puffs = near(puffs_at(steam.source, view.experiment.station.valid_at))
    depths = crossed_by_sunlight([(puffs, steam)], spots, sun)
    high = float(compass(np.array([NORTH]), np.array([EAST]))[0, 2] @ sun)
    zenith = np.full(len(spots), math.degrees(math.acos(high)))
    angles = SkyAngles(zeniths=zenith, views=0 * zenith, azimuths=0 * zenith)
    each = mixed(depths, band, angles, np.full(len(spots), high))
    lost = shared({kind: 1 - one.sun_totals for kind, one in each.items()}, depths)
    stopped = shared({kind: 1 - one.sun_directs for kind, one in each.items()}, depths)
    assert np.abs(taken.sum(axis=0) - lost.sum(axis=0)).max() < 0.05 * stopped.sum(axis=0).max()
