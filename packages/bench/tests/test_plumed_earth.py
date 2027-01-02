"""Tests of plumes over the ground, against light put together by hand for one pixel at a time."""

import math
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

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
from pact.bench.world.plumed_earth import WIDENING, PlumedEarth, SimulatedPlume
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
from pact.bench.world.weather import read_weather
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


@cache
def flat() -> ClearEarth:
    """Land as high as the ground in the record of the weather."""
    return land(np.full((3, 3), FLOOR))


@cache
def plume(
    name: str, season: str, seed: int = 1, north: float = 0, east: float = 0
) -> SimulatedPlume:
    """Let a stack or a cooling tower stand some meters from the middle of the land."""
    weather = read_weather((LAND / f"{season}.csv").read_text(encoding="utf-8"))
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
            flows={Particles.SMOKE: 2000.0} if name == "smoke" else flows,
            weather=weather,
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
    puffs: Puffs, home: SimulatedPlume, starts: Values, way: Values, wider: float = 0
) -> Values:
    """Add up how much of each kind some lines cross, with the bell curve in space.

    The last column is the sum of depths times height. `wider` spreads each puff by so many times
    its height above the ground.
    """
    north, east = (float(one) for one in geodetic(home.truth.source))
    shrink = METERS_PER_DEGREE * math.cos(math.radians(north))
    places = earth_places(
        north + puffs.centers[:, 1] / METERS_PER_DEGREE,
        east + puffs.centers[:, 0] / shrink,
        puffs.centers[:, 2],
    )
    axes = compass(np.array(north), np.array(east))
    spread = (wider * (puffs.centers[:, 2] - FLOOR))[:, None, None] ** 2 * np.eye(3)
    bends = np.linalg.inv(puffs.shapes + spread)
    way = way @ axes.T
    away = (starts[:, None] - places) @ axes.T
    along = np.einsum("i,nij,j->n", way, bends, way)
    side = np.einsum("pni,nij,j->pn", away, bends, way)
    reach = np.einsum("pni,nij,pnj->pn", away, bends, away) - side**2 / along
    sizes = 2 * np.pi * np.sqrt(along / np.linalg.det(bends))
    shares = np.exp(-reach / 2) / sizes
    heights = puffs.areas.sum(axis=1) * puffs.centers[:, 2]
    total: Values = shares @ np.column_stack([puffs.areas, heights])
    return total


def mixed(
    depths: Values, band: Band, angles: SkyAngles, cosines: Values
) -> dict[Particles, LayerLight]:
    """Look up each kind of particles as if it filled the whole plume."""
    total = depths.sum(axis=1) * cosines
    return {kind: layer_light(layer_tables()[kind], band, angles, total) for kind in KINDS}


def shared(each: dict[Particles, Values], depths: Values) -> Values:
    """Let every kind of particles count by its share of the depth."""
    total = np.maximum(depths.sum(axis=1), 1e-30)
    return np.sum(
        [(depths[:, one] / total)[:, None] * values for one, values in enumerate(each.values())],
        axis=0,
    )


def by_hand(view: TrueView, band: Band, plumes: list[SimulatedPlume]) -> tuple[Values, Values]:
    """Put the light of every pixel together by itself. The second result is what the plumes stop.

    Only the light of the ground without plumes comes from the code, which has tests of its own.
    """
    rows, columns = pixels()
    parts = flat().parts(flat().lighting(view, band), band, rows.ravel(), columns.ravel())
    spots = places_at(
        view, rows.ravel().astype(np.float64), columns.ravel().astype(np.float64), Meters(FLOOR)
    )
    station = view.experiment.station
    eye = np.array(
        [float(one) for one in (station.position.x, station.position.y, station.position.z)]
    )
    sun = sun_at(station.valid_at)
    up = compass(np.array([NORTH]), np.array([EAST]))[0]
    line = eye - spots[len(spots) // 2]
    line /= np.linalg.norm(line)
    seen, high = float(up[2] @ line), float(up[2] @ sun.direction)
    level = (sun.direction @ line - high * seen) / math.sqrt((1 - high**2) * (1 - seen**2))
    turned = math.degrees(math.acos(min(max(-level, -1), 1)))
    many = np.ones(len(spots))
    angles = SkyAngles(
        zeniths=math.degrees(math.acos(high)) * many,
        views=math.degrees(math.acos(seen)) * many,
        azimuths=turned * many,
    )
    image = np.zeros((len(spots), len(KINDS) + 1))
    dark, glow = image.copy(), image.copy()
    for plume in plumes:
        puffs = puffs_at(plume.source, station.valid_at)
        image += crossed(puffs, plume, spots, line)
        dark += crossed(puffs, plume, spots, sun.direction)
        glow += crossed(puffs, plume, spots, sun.direction, WIDENING)
    depths, heights = image[:, :-1], image[:, -1] / np.maximum(image[:, :-1].sum(axis=1), 1e-30)
    first = 0 if band is Band.VISIBLE else len(NARROW_BANDS[Band.VISIBLE])
    strengths = np.array(
        [layer_tables()[kind].strengths[first : first + len(NARROW_BANDS[band])] for kind in KINDS]
    )
    lit = mixed(depths, band, angles, seen * many)
    shade = mixed(glow[:, :-1], band, angles, high * many)
    straight = np.exp(-dark[:, :-1] @ strengths)
    spread = shared(
        {kind: one.sun_totals - one.sun_directs for kind, one in shade.items()}, glow[:, :-1]
    )
    below = parts.paths + parts.sunny * (straight + spread) + parts.others + parts.waves * straight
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
    """List the middle of every fourth pixel."""
    rows, columns = np.meshgrid(
        np.arange(0, OPTICS.height, 4, dtype=np.float32),
        np.arange(0, OPTICS.width, 4, dtype=np.float32),
        indexing="ij",
    )
    return rows, columns


KIND_OF_PLUME = st.sampled_from(["steam", "smoke", "soot"])
SEASONS = st.sampled_from(["summer", "winter"])
GIMBALS = st.sampled_from([90.0, 55.0, 42.0, 125.0])
BANDS = st.sampled_from(list(Band))


@settings(max_examples=25, deadline=None)
@given(KIND_OF_PLUME, SEASONS, BANDS, GIMBALS, st.integers(0, 50), st.sampled_from([0, 17.3, 60]))
def test_light_adds_up(
    name: str, season: str, band: Band, gimbal: float, seed: int, minute: float
) -> None:
    """Over the whole image, and for most pixels by itself. Two plumes may overlap."""
    plumes = [plume(name, season, seed), plume("smoke", season, seed + 1, 300, 400)]
    view = looking(gimbal, season, minute)
    exact, stopped = by_hand(view, band, plumes)
    found = PlumedEarth(flat(), plumes).light(view, band, *pixels()).reshape(exact.shape)
    assert stopped.max() > 0.3
    off = np.abs(found / exact - 1)
    assert np.percentile(off, 99) < 0.01
    assert found.mean(axis=0) == pytest.approx(exact.mean(axis=0), rel=0.002)


@settings(max_examples=12, deadline=None)
@given(KIND_OF_PLUME, SEASONS, BANDS, GIMBALS, st.integers(0, 50))
def test_judges_know_how_much_of_each_plume_is_in_the_way(
    name: str, season: str, band: Band, gimbal: float, seed: int
) -> None:
    """In the middle of the range of light. The other plume has a line of its own."""
    plumes = [plume(name, season, seed), plume("smoke", season, seed + 1, 300, 400)]
    view = looking(gimbal, season)
    found = PlumedEarth(flat(), plumes).truth(view, band, *pixels())
    assert [one.plume for one in found] == [one.truth for one in plumes]
    for truth, one in zip(found, plumes, strict=True):
        exact = by_hand(view, band, [one])[1]
        middle = exact[:, exact.shape[1] // 2].reshape(truth.depth.shape)
        assert truth.depth == pytest.approx(middle, rel=0.01, abs=0.002 * float(middle.max()))
        assert truth.cloud_depth.shape == truth.depth.shape
        assert truth.cloud_depth.max() == 0


@settings(max_examples=12, deadline=None)
@given(KIND_OF_PLUME, SEASONS, BANDS, GIMBALS, st.integers(0, 50))
def test_a_plume_can_be_taken_out_of_view(
    name: str, season: str, band: Band, gimbal: float, seed: int
) -> None:
    """Its shadow stays. Where it is not in the way, not even the last digit of the light changes."""
    plumes = [plume(name, season, seed), plume("smoke", season, seed + 1, 300, 400)]
    gone, other = (one.truth.name for one in plumes)
    view, scene = looking(gimbal, season), PlumedEarth(flat(), plumes)
    light = scene.light(view, band, *pixels())
    less, none = scene.without(gone), scene.without(gone).without(other)
    depth = scene.truth(view, band, *pixels())[0].depth
    changed = (less.light(view, band, *pixels()) != light).any(axis=-1)
    assert not changed[depth == 0].any()
    assert changed[depth > 0.05].all()
    assert [one.plume.name for one in less.truth(view, band, *pixels())] == [other]
    assert none.truth(view, band, *pixels()) == ()
    clear = flat().light(view, band, *pixels())
    shadows = none.light(view, band, *pixels())
    assert (shadows <= clear * 1.02).all()
    assert shadows.min() < 0.99 * clear.min()
    with pytest.raises(KeyError, match="nobody"):
        scene.without("nobody")


@settings(max_examples=12, deadline=None)
@given(
    BANDS, GIMBALS, st.sampled_from([(150_000, 0), (0, 150_000), (-150_000, 0), (0, -7_000_000)])
)
def test_plumes_far_away_change_nothing(band: Band, gimbal: float, away: tuple[int, int]) -> None:
    """Beside the image, behind the cameras, or on the other side of the Earth."""
    view = looking(gimbal, "summer")
    for plumes in ([], [plume("smoke", "summer", 1, *away)]):
        scene = PlumedEarth(flat(), plumes)
        light = scene.light(view, band, *pixels())
        assert np.array_equal(light, flat().light(view, band, *pixels()))
        assert scene.truth(view, band, *pixels()) == ()


@settings(max_examples=10, deadline=None)
@given(BANDS, GIMBALS, st.integers(0, 50), st.integers(1, 1300))
def test_any_points_of_the_image_can_be_asked_for(
    band: Band, gimbal: float, seed: int, many: int
) -> None:
    """In any shape and order, each has the same light, and an image does not hang on to the last."""
    scene = PlumedEarth(flat(), [plume("smoke", "summer", seed)])
    view = looking(gimbal, "summer")
    rows, columns = pixels()
    image = scene.light(view, band, rows, columns).reshape(rows.size, -1)
    some = np.random.default_rng(seed).integers(0, rows.size, many)
    scene.light(looking(gimbal, "summer", 40), band, rows, columns)
    found = scene.light(view, band, rows.ravel()[some], columns.ravel()[some])
    assert found == pytest.approx(image[some], rel=1e-4)


def ridge(height: float, away: float, width: float) -> ClearEarth:
    """Raise a wall from north to south, some meters east of the stacks."""
    size = 1601
    shrink = METERS_PER_DEGREE * math.cos(math.radians(NORTH))
    east = np.linspace(-3, 3, size) * shrink
    heights = FLOOR + height * np.clip(1.5 - np.abs(east - away) / width, 0, 1)
    return land(np.tile(heights, (size, 1)))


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


@settings(max_examples=10, deadline=None)
@given(st.sampled_from(["summer", "winter"]), st.integers(0, 50), st.sampled_from([0.0, 1000.0]))
def test_plumes_rise_over_hills(season: str, seed: int, height: float) -> None:
    """Above a plateau around the stack, smoke that was lower than it is seen all the same."""
    size = 801
    rows, columns = np.meshgrid(np.linspace(-2, 2, size), np.linspace(-3, 3, size), indexing="ij")
    near = np.hypot(rows, columns * math.cos(math.radians(NORTH))) * METERS_PER_DEGREE
    hills = land(FLOOR + height * np.clip((near - 1000) / 1000, 0, 1))
    view = looking(90.0, season)
    found, even = (
        PlumedEarth(earth, [plume("smoke", season, seed)]).truth(view, Band.VISIBLE, *pixels())[0]
        for earth in (hills, flat())
    )
    assert float(found.depth.sum()) == pytest.approx(float(even.depth.sum()), rel=0.03)
