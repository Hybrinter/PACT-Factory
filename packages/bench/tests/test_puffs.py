"""Tests of puffs: what comes out stays in them, and a film of them runs smoothly."""

import math
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.world.layers import Particles
from pact.bench.world.puffs import (
    BLOCK,
    CLUMPS,
    EVEN_LAYER,
    FADING_AGE,
    KINDS,
    LEAST_SHARE,
    LONGEST,
    PART_SIZE,
    PARTS,
    SHORTEST,
    SLOWEST_FADING,
    SPACING,
    TURNING,
    TURNING_START,
    TYPICAL,
    WAVES,
    Puffs,
    PuffSource,
    _leaving,
    puffs_at,
)
from pact.bench.world.rise import LIFETIME, RICHNESS, Course, Outlet, courses, most_vapor
from pact.bench.world.smooth import blended
from pact.bench.world.weather import WeatherRecord, air_column, read_weather
from pact.common.contracts.units import Celsius, Meters, MetersPerSecond, Seconds

LAND = Path(__file__).parent / "land"
SMOKE = KINDS.index(Particles.SMOKE)
WATER = KINDS.index(Particles.DROPLETS)
FLOW = 300.0
GROUND = 110.0

type Values = NDArray[np.float64]


@cache
def weather(season: str) -> WeatherRecord:
    """Read two hours of real weather."""
    return read_weather((LAND / f"{season}.csv").read_text(encoding="utf-8"))


@cache
def source(season: str, seed: int, what: str = "stack", flow: float = FLOW) -> PuffSource:
    """Put a stack or a cooling tower into real weather."""
    wet = what == "tower"
    water = float(most_vapor(np.array([305.0]), np.array([99_000.0]))[0])
    outlet = Outlet(
        height=Meters(GROUND + (115 if wet else 150)),
        radius=Meters(27 if wet else 3),
        speed=MetersPerSecond(4 if wet else 15),
        temperature=Celsius(31.85 if wet else 130),
        water=water + 0.001 if wet else 0.0,
    )
    return PuffSource(
        outlet=outlet,
        ground=Meters(GROUND),
        flows={Particles.SMOKE: flow} if flow else {},
        weather=weather(season),
        seed=seed,
    )


def moment(one: PuffSource, share: float) -> Seconds:
    """Choose a moment between the two of its weather."""
    first, last = one.weather.moments
    return Seconds(float(first + share * (last - first)))


@cache
def _course_for(outlet: Outlet, ground: Meters, record: WeatherRecord, share: float) -> Course:
    """Follow the mean way of a plume at such a moment, shared across seeds."""
    first, last = record.moments
    when = Seconds(float(first + share * (last - first)))
    return courses([outlet], [air_column(record, when, ground)])[0]


def course(one: PuffSource, share: float) -> Course:
    """Follow the mean way of a plume at such a moment."""
    return _course_for(one.outlet, one.ground, one.weather, share)


def smoke(puffs: Puffs) -> Puffs:
    """Pick the puffs of smoke."""
    some = puffs.areas[:, SMOKE] > 0
    return Puffs(centers=puffs.centers[some], shapes=puffs.shapes[some], areas=puffs.areas[some])


SEEDS = st.integers(0, 2**31)
SEASONS = st.sampled_from(["summer", "winter"])
SHARES = st.floats(0, 1)


@settings(max_examples=15, deadline=None)
@given(SEASONS, SEEDS, SHARES, st.floats(1, 1000))
def test_all_smoke_of_the_last_hour_is_in_the_puffs(
    season: str, seed: int, share: float, flow: float
) -> None:
    """The oldest of it fades out. Clumps hold more or less, but the same in the mean.

    Old puffs stand for many seconds each, so that the sum varies as if there were 180 even ones.
    """
    one = source(season, seed, flow=flow)
    found = puffs_at(one, moment(one, share))
    lasts = (LIFETIME + FADING_AGE) / 2
    independent = 180
    doubt = 5 * math.sqrt(math.expm1(CLUMPS**2) / (PARTS * independent))
    assert found.areas[:, SMOKE].sum() == pytest.approx(flow * lasts, rel=doubt)
    assert (
        found.areas[
            :, [WATER, *(KINDS.index(kind) for kind in (Particles.SOOT, Particles.DUST))]
        ].max()
        == 0
    )
    assert (np.linalg.eigvalsh(found.shapes) > 0).all()


@settings(max_examples=8, deadline=None)
@given(SEASONS, SEEDS, st.floats(0, 0.99), st.sampled_from(["stack", "tower"]), st.floats(0.05, 2))
def test_a_film_runs_smoothly(season: str, seed: int, share: float, what: str, step: float) -> None:
    """Nothing jumps: what is where, and how wide, changes no faster than the wind blows."""
    one = source(season, seed, what=what)
    begin = float(moment(one, share))
    first, second = (_summed(puffs_at(one, Seconds(begin + more))) for more in (0, step))
    fastest = 50.0
    assert second[0] == pytest.approx(first[0], rel=0.01 * step + 0.002)
    assert np.abs(second[1] - first[1]).max() < fastest * step
    assert second[2] == pytest.approx(first[2], rel=0.05 * step + 0.01)


def _summed(puffs: Puffs) -> tuple[float, Values, float]:
    """Find the whole area of a plume, its middle and its length."""
    weights = puffs.areas.sum(axis=1)
    middle = np.average(puffs.centers, axis=0, weights=weights)
    away = np.sum((puffs.centers - middle) ** 2, axis=1)
    return float(weights.sum()), middle, float(np.sqrt(np.average(away, weights=weights)))


@settings(max_examples=5, deadline=None)
@given(SEASONS, SHARES)
def test_many_plumes_follow_the_mean_way(season: str, share: float) -> None:
    """Eddies push each plume to another side. In the mean of many, they cancel out."""
    middles = [
        _summed(smoke(puffs_at(source(season, seed), moment(source(season, seed), share))))[1]
        for seed in range(20)
    ]
    way = course(source(season, 0), share)
    ages = np.linspace(0, LIFETIME, 2000)
    left = np.clip((LIFETIME - ages) / (LIFETIME - FADING_AGE), 0, 1)
    mean = [np.average(np.interp(ages, way.ages, one), weights=left) for one in way.places.T]
    far = float(np.hypot(mean[0], mean[1]))
    apart = np.std(middles, axis=0)
    assert np.hypot(*(np.mean(middles, axis=0) - mean)[:2]) < 0.1 * far + apart[:2].max()
    assert apart[:2].max() > 20
    assert np.hypot(*apart[:2]) < 0.5 * far


@cache
def _expected_droplet_area(season: str, end: int) -> float:
    """Integrate expected droplet area over clumps for one hourly weather entry."""
    points, weights = np.polynomial.hermite_e.hermegauss(30)
    rich = np.exp(CLUMPS * points - CLUMPS**2 / 2)
    ages = np.linspace(0, FADING_AGE, 2000)
    way = course(source(season, 0, what="tower", flow=0), end)
    by_age = [np.interp(ages, way.ages, areas) for areas in way.droplet_areas.T]
    even = np.array([np.interp(rich, RICHNESS, areas) for areas in np.array(by_age).T])
    return float(np.trapezoid(even @ weights / weights.sum(), ages))


@settings(max_examples=5, deadline=None)
@given(SEASONS, SHARES)
def test_steam_holds_as_many_droplets_as_its_clumps(season: str, share: float) -> None:
    """The richness of clumps is spread like a bell curve of its logarithm, around a mean of 1."""
    several = [source(season, seed, what="tower", flow=0) for seed in range(20)]
    found = [puffs_at(one, moment(one, share)).areas.sum(axis=0) for one in several]
    expected = (1 - share) * _expected_droplet_area(season, 0) + share * _expected_droplet_area(
        season, 1
    )
    assert np.mean(found, axis=0)[WATER] == pytest.approx(expected, rel=0.15)
    assert np.delete(found, WATER, axis=1).max() == 0


@settings(max_examples=15, deadline=None)
@given(SEASONS, SEEDS, SHARES)
def test_plumes_stay_between_ground_and_ceiling(season: str, seed: int, share: float) -> None:
    """One that has risen through the ceiling may be above it."""
    one = source(season, seed)
    found = puffs_at(one, moment(one, share))
    air = air_column(one.weather, moment(one, share), one.ground)
    highest = max(float(air.ceiling), *(course(one, end).places[:, 2].max() for end in (0, 1)))
    assert found.centers[:, 2].min() >= air.heights[0]
    assert found.centers[:, 2].max() <= highest + 1
    thick = np.sqrt(found.shapes[:, 2, 2])
    assert thick[:200].max() < highest - air.heights[0]


@settings(max_examples=5, deadline=None)
@given(SEASONS, SEEDS, st.sampled_from([0, 1]))
def test_at_the_full_hour_only_its_own_weather_counts(season: str, seed: int, end: int) -> None:
    """So the plume does not jump where one pair of hours follows another."""
    one = source(season, seed)
    numbers = one.weather.numbers.copy()
    numbers[1 - end] = numbers[end]
    steady = replace(one, weather=replace(one.weather, numbers=numbers))
    first, second = (puffs_at(each, moment(one, end)) for each in (one, steady))
    np.testing.assert_allclose(first.centers, second.centers, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(first.areas, second.areas, rtol=1e-6, atol=1e-12)


@settings(max_examples=10, deadline=None)
@given(SEASONS, SEEDS, st.floats(1, 1e6), st.sampled_from([0, 1]))
def test_unknown_weather_is_refused(season: str, seed: int, beyond: float, end: int) -> None:
    """The record has to reach over the moment."""
    one = source(season, seed)
    first, last = one.weather.moments
    with pytest.raises(ValueError, match="the weather is known from"):
        puffs_at(one, Seconds([float(first - beyond), float(last + beyond)][end]))


def test_leaving_octaves_weights_and_spacings() -> None:
    """Fast direct check of puff release rounding, octave thinning, tail fading and spacings."""
    each_low, weights_low, spacings_low = _leaving(Seconds(1000.9))
    each_high, _, _ = _leaving(Seconds(1001.1))
    assert each_low[0] == 500
    assert each_high[0] == 501
    ages = 1000.9 - SPACING * each_low
    assert ages.max() < LIFETIME
    assert (weights_low > 0).all()
    assert len(each_low) < LIFETIME / SPACING
    octaves = np.log2(np.maximum(ages / 160.0, 1))
    level = octaves.astype(np.int64)
    step = 2**level
    assert (each_low % step == 0).all()
    np.testing.assert_allclose(spacings_low, SPACING * 2**octaves, rtol=1e-12)
    mid = (ages > 200) & (ages < 280)
    even = mid & (each_low % (2 * step) == 0)
    odd = mid & (each_low % (2 * step) != 0)
    assert even.any()
    assert odd.any()
    assert weights_low[even].mean() > weights_low[odd].mean()
    fading = ages > FADING_AGE
    assert fading.any()
    expected_tail = (
        SPACING
        * step[fading]
        * np.where(
            each_low[fading] % (2 * step[fading]) == 0,
            1 + octaves[fading] - level[fading],
            1 - octaves[fading] + level[fading],
        )
        * (LIFETIME - ages[fading])
        / (LIFETIME - FADING_AGE)
    )
    np.testing.assert_allclose(weights_low[fading], expected_tail, rtol=1e-12)


def test_puffs_at_works_with_three_hour_weather() -> None:
    """Weather records with more than two entries slice only the bracketing pair of hours."""
    one = source("winter", 1)
    record = one.weather
    extra_moment = record.moments[-1] + 3600.0
    three_hours = replace(
        record,
        moments=np.append(record.moments, extra_moment),
        numbers=np.concatenate([record.numbers, record.numbers[-1:]]),
    )
    extended = replace(one, weather=three_hours)
    found = puffs_at(extended, Seconds(float(record.moments[0] + 900.0)))
    assert len(found.centers) > 0
    assert (found.areas.sum(axis=1) > 0).all()


def test_single_plume_smoke_and_steam_basics() -> None:
    """Fast deterministic check of puffs_at so broken formulas fail before statistical tests."""
    for what, kind, flow in (("stack", SMOKE, FLOW), ("tower", WATER, 0.0)):
        one = source("winter", 1, what=what, flow=flow)
        when = moment(one, 0.3)
        found = puffs_at(one, when)
        assert len(found.centers) > 0
        assert (found.areas.sum(axis=1) > 0).all()
        assert found.areas[:, kind].sum() > 0
        assert (np.linalg.eigvalsh(found.shapes) > 0).all()
        air = air_column(one.weather, when, one.ground)
        assert found.centers[:, 2].min() >= air.heights[0]
        now = float(when)
        every = math.floor(now / SPACING + 0.5) - 5
        release, age = SPACING * every, now - SPACING * every
        middle = middle_of(one, 0.3, release, age)
        along = middle_of(one, 0.3, release - SPACING / 2, age + SPACING / 2)
        along = (along - middle_of(one, 0.3, release + SPACING / 2, age - SPACING / 2)) / 2
        chances = np.random.default_rng([1, every // BLOCK]).normal(size=(BLOCK, PARTS, 7))
        first, second, rich = np.split(chances[every % BLOCK, 0], [3, 6])
        turn = TURNING * math.log(1 + age / TURNING_START)
        aside = math.cos(turn) * first + math.sin(turn) * second
        clump = math.exp(CLUMPS * float(rich[0]) - CLUMPS**2 / 2)
        ways = [course(one, end) for end in (0, 1)]
        wide, wet, steam = (
            0.7 * before + 0.3 * after
            for before, after in zip(*(_sizes(way, age, clump) for way in ways), strict=True)
        )
        size, area = (
            (wide, FLOW * clump) if kind == SMOKE else (max(wet, LEAST_SHARE * wide), steam)
        )
        if area > 0:
            floor, top = float(air.heights[0]), max(float(air.ceiling), middle[2])
            place = middle + math.sqrt(1 - PART_SIZE**2) * size * aside
            place[2] = turned_back(place[2], floor, top)
            some = np.flatnonzero(found.areas[:, kind])
            nearest = some[np.argmin(np.linalg.norm(found.centers[some] - place, axis=1))]
            assert found.centers[nearest] == pytest.approx(place, abs=1e-4)
            assert found.areas[nearest, kind] == pytest.approx(area * SPACING / PARTS, rel=1e-6)
            tall = min(PART_SIZE * size, EVEN_LAYER * (top - floor))
            shape = np.diag([(PART_SIZE * size) ** 2] * 2 + [tall**2]) + np.outer(along, along)
            assert found.shapes[nearest] == pytest.approx(shape, rel=1e-4, abs=1e-4)


def test_neighbors_hang_together_and_clumps_differ() -> None:
    """Puffs that left one after the other overlap, and no two plumes look alike."""
    one, other = source("winter", 1), source("winter", 2)
    found, different = (smoke(puffs_at(each, moment(each, 0.4))) for each in (one, other))
    middles = found.centers[: 4 * PARTS * 20].reshape(-1, PARTS, 3).mean(axis=1)
    apart = np.linalg.norm(np.diff(middles, axis=0), axis=1)
    lengths = np.sqrt(np.linalg.eigvalsh(found.shapes[::PARTS][: len(apart)])[:, -1])
    assert np.median(apart / lengths) < 3
    assert np.std(np.log(found.areas[:200, SMOKE])) == pytest.approx(CLUMPS, rel=0.25)
    assert np.abs(found.centers[:400] - different.centers[:400]).max() > 20


def pushed(one: PuffSource, end: int, release: float, age: float) -> list[float]:
    """Add up how far each large eddy of one hour has carried a puff to the east, north and up."""
    starts = float(one.weather.moments[end])
    air, way = air_column(one.weather, Seconds(starts), one.ground), course(one, end)
    height = way.places[90, 2]
    gust, lift, size, east, north = (
        float(np.interp(height, air.heights, values))
        for values in (air.gusts, air.lifts, air.eddies, air.easts, air.norths)
    )
    chance = np.random.default_rng((one.seed, int(starts)))
    rates, phases = chance.normal(size=(3, WAVES)), chance.uniform(0, 2 * math.pi, size=(3, WAVES))
    ratios = SHORTEST * (LONGEST / SHORTEST) ** (np.arange(WAVES) / (WAVES - 1))
    shares = ratios ** (2 / 3) / (1 + (ratios / TYPICAL) ** 2)
    strengths = np.array([gust, gust, lift])[:, None]
    turns = 2 * math.pi / (ratios * size)
    speeds = strengths * np.sqrt(2 * shares / shares.sum())
    slows = (SLOWEST_FADING + np.abs(rates)) * turns * strengths
    begins = turns * math.hypot(east, north, gust) * (release - starts) + phases
    moved = np.sum(speeds * (np.sin(begins + age * slows) - np.sin(begins)) / slows, axis=1)
    return moved.tolist()


def turned_back(height: float, floor: float, top: float) -> float:
    """Reflect a height at the ground and at the top of the mixed air."""
    above = abs(height - floor)
    return floor + (2 * (top - floor) - above if above > top - floor else above)


def middle_of(one: PuffSource, share: float, release: float, age: float) -> Values:
    """Find the middle of one puff: the mean way, and the eddies of both hours."""
    ways = [course(one, end) for end in (0, 1)]
    first, last = (
        np.array([np.interp(age, way.ages, values) for values in way.places.T]) for way in ways
    )
    mean = (1 - share) * first + share * last
    found = mean + math.cos(share * math.pi / 2) * np.array(pushed(one, 0, release, age))
    found += math.sin(share * math.pi / 2) * np.array(pushed(one, 1, release, age))
    air = air_column(one.weather, moment(one, share), one.ground)
    top = max(float(air.ceiling), mean[2])
    found[2] = turned_back(found[2], float(air.heights[0]), top)
    return found


@settings(max_examples=15, deadline=None)
@given(
    SEASONS,
    st.integers(0, 1000),
    st.sampled_from([0.0, 0.2, 0.77]),
    st.sampled_from(["stack", "tower"]),
    st.tuples(st.integers(1, 78), st.integers(0, PARTS - 1)),
)
def test_each_young_puff_is_where_it_should_be(
    season: str, seed: int, share: float, what: str, which: tuple[int, int]
) -> None:
    """One part of one puff by hand: its place, how wide and long it is, and what it holds."""
    one, (number, part) = source(season, seed, what=what), which
    now = float(moment(one, share))
    every = math.floor(now / SPACING + 0.5) - number
    release, age = SPACING * every, now - SPACING * every
    middle = middle_of(one, share, release, age)
    along = middle_of(one, share, release - SPACING / 2, age + SPACING / 2)
    along = (along - middle_of(one, share, release + SPACING / 2, age - SPACING / 2)) / 2
    chances = np.random.default_rng([seed, every // BLOCK]).normal(size=(BLOCK, PARTS, 7))
    first, second, rich = np.split(chances[every % BLOCK, part], [3, 6])
    turn = TURNING * math.log(1 + age / TURNING_START)
    aside = math.cos(turn) * first + math.sin(turn) * second
    clump = math.exp(CLUMPS * float(rich[0]) - CLUMPS**2 / 2)
    ways = [course(one, end) for end in (0, 1)]
    wide, wet, steam = (
        (1 - share) * before + share * after
        for before, after in zip(*(_sizes(way, age, clump) for way in ways), strict=True)
    )
    air = air_column(one.weather, moment(one, share), one.ground)
    floor, top = float(air.heights[0]), max(float(air.ceiling), middle[2])
    found = puffs_at(one, moment(one, share))
    for kind, size, area in (
        (SMOKE, wide, FLOW * clump),
        (WATER, max(wet, LEAST_SHARE * wide), steam),
    ):
        if area == 0:
            continue
        place = middle + math.sqrt(1 - PART_SIZE**2) * size * aside
        place[2] = turned_back(place[2], floor, top)
        some = np.flatnonzero(found.areas[:, kind])
        nearest = some[np.argmin(np.linalg.norm(found.centers[some] - place, axis=1))]
        assert found.centers[nearest] == pytest.approx(place, abs=1e-4)
        assert found.areas[nearest, kind] == pytest.approx(area * SPACING / PARTS, rel=1e-6)
        tall = min(PART_SIZE * size, EVEN_LAYER * (top - floor))
        shape = np.diag([(PART_SIZE * size) ** 2] * 2 + [tall**2]) + np.outer(along, along)
        assert found.shapes[nearest] == pytest.approx(shape, rel=1e-4, abs=1e-4)


def _sizes(way: Course, age: float, clump: float) -> tuple[float, float, float]:
    """Look up how wide smoke and droplets are at some age, and how much light the droplets stop."""
    axes, wanted = (way.ages, np.array(RICHNESS)), (np.array(age), np.array(clump))
    return (
        float(np.interp(age, way.ages, way.spreads)),
        float(blended(way.droplet_spreads, axes, wanted)),
        float(blended(way.droplet_areas, axes, wanted)),
    )
