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
    CLUMPS,
    FADING_AGE,
    KINDS,
    PARTS,
    Puffs,
    PuffSource,
    puffs_at,
)
from pact.bench.world.rise import LIFETIME, RICHNESS, Course, Outlet, courses, most_vapor
from pact.bench.world.weather import air_column, read_weather
from pact.common.contracts.units import Celsius, Meters, MetersPerSecond, Seconds

LAND = Path(__file__).parent / "land"
SMOKE = KINDS.index(Particles.SMOKE)
WATER = KINDS.index(Particles.DROPLETS)
FLOW = 300.0
GROUND = 110.0

type Values = NDArray[np.float64]


@cache
def source(season: str, seed: int, what: str = "stack", flow: float = FLOW) -> PuffSource:
    """Put a stack or a cooling tower into real weather."""
    wet = what == "tower"
    weather = read_weather((LAND / f"{season}.csv").read_text(encoding="utf-8"))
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
        weather=weather,
        seed=seed,
    )


def moment(one: PuffSource, share: float) -> Seconds:
    """Choose a moment between the two of its weather."""
    first, last = one.weather.moments
    return Seconds(float(first + share * (last - first)))


def course(one: PuffSource, share: float) -> Course:
    """Follow the mean way of a plume at such a moment."""
    return courses([one.outlet], [air_column(one.weather, moment(one, share), one.ground)])[0]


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
    """The oldest of it fades out. Clumps hold more or less, but the same in the mean."""
    one = source(season, seed, flow=flow)
    found = puffs_at(one, moment(one, share))
    lasts = (LIFETIME + FADING_AGE) / 2
    doubt = 4 * CLUMPS / math.sqrt(PARTS * 400)
    assert found.areas[:, SMOKE].sum() == pytest.approx(flow * lasts, rel=doubt)
    assert (
        found.areas[
            :, [WATER, *(KINDS.index(kind) for kind in (Particles.SOOT, Particles.DUST))]
        ].max()
        == 0
    )
    assert (np.linalg.eigvalsh(found.shapes) > 0).all()


@settings(max_examples=15, deadline=None)
@given(SEASONS, SEEDS, st.floats(0, 0.99), st.sampled_from(["stack", "tower"]), st.floats(0.05, 2))
def test_a_film_runs_smoothly(season: str, seed: int, share: float, what: str, step: float) -> None:
    """Nothing jumps: what is where, and how wide, changes no faster than the wind blows."""
    one = source(season, seed, what=what)
    begin = float(moment(one, share))
    first, second = (_summed(puffs_at(one, Seconds(begin + more))) for more in (0, step))
    fastest = 30.0
    assert second[0] == pytest.approx(first[0], rel=0.01 * step + 0.002)
    assert np.abs(second[1] - first[1]).max() < fastest * step
    assert second[2] == pytest.approx(first[2], rel=0.05 * step + 0.01)


def _summed(puffs: Puffs) -> tuple[float, Values, float]:
    """Find the whole area of a plume, its middle and its length."""
    weights = puffs.areas.sum(axis=1)
    middle = np.average(puffs.centers, axis=0, weights=weights)
    away = np.sum((puffs.centers - middle) ** 2, axis=1)
    return float(weights.sum()), middle, float(np.sqrt(np.average(away, weights=weights)))


@settings(max_examples=10, deadline=None)
@given(SEASONS, SHARES)
def test_many_plumes_follow_the_mean_way(season: str, share: float) -> None:
    """Eddies push each plume to another side. In the mean of many, they cancel out."""
    middles = [
        _summed(smoke(puffs_at(source(season, seed), moment(source(season, seed), share))))[1]
        for seed in range(30)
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


@settings(max_examples=10, deadline=None)
@given(SEASONS, SHARES)
def test_steam_holds_as_many_droplets_as_its_clumps(season: str, share: float) -> None:
    """The richness of clumps is spread like a bell curve of its logarithm, around a mean of 1."""
    several = [source(season, seed, what="tower", flow=0) for seed in range(30)]
    found = [puffs_at(one, moment(one, share)).areas.sum(axis=0) for one in several]
    points, weights = np.polynomial.hermite_e.hermegauss(30)
    rich = np.exp(CLUMPS * points - CLUMPS**2 / 2)
    ages = np.linspace(0, FADING_AGE, 20_000)
    expected = 0.0
    hours = [course(several[0], end) for end in (0, 1)]
    for way, part in zip(hours, (1 - share, share), strict=True):
        by_age = [np.interp(ages, way.ages, areas) for areas in way.droplet_areas.T]
        even = np.array([np.interp(rich, RICHNESS, areas) for areas in np.array(by_age).T])
        expected += part * float(np.trapezoid(even @ weights / weights.sum(), ages))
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


@settings(max_examples=10, deadline=None)
@given(SEASONS, SEEDS, st.sampled_from([0, 1]))
def test_at_the_full_hour_only_its_own_weather_counts(season: str, seed: int, end: int) -> None:
    """So the plume does not jump where one pair of hours follows another."""
    one = source(season, seed)
    numbers = one.weather.numbers.copy()
    numbers[1 - end] = numbers[end]
    steady = replace(one, weather=replace(one.weather, numbers=numbers))
    first, second = (puffs_at(each, moment(one, end)) for each in (one, steady))
    assert first.centers == pytest.approx(second.centers, abs=1e-6)
    assert first.areas == pytest.approx(second.areas)


@settings(max_examples=10, deadline=None)
@given(SEASONS, SEEDS, st.floats(1, 1e6), st.sampled_from([0, 1]))
def test_unknown_weather_is_refused(season: str, seed: int, beyond: float, end: int) -> None:
    """The record has to reach over the moment."""
    one = source(season, seed)
    first, last = one.weather.moments
    with pytest.raises(ValueError, match="the weather is known from"):
        puffs_at(one, Seconds([float(first - beyond), float(last + beyond)][end]))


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
