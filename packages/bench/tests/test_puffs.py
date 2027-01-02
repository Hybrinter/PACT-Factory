"""Tests of puffs: what comes out stays in them, and a film of them runs smoothly."""

import math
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
from pact.bench.world.rise import LIFETIME, Course, Outlet, courses, most_vapor
from pact.bench.world.weather import air_column, read_weather
from pact.common.contracts.units import Celsius, Meters, MetersPerSecond, Seconds

LAND = Path(__file__).parent / "land"
SMOKE = KINDS.index(Particles.SMOKE)
WATER = KINDS.index(Particles.DROPLETS)
FLOW = 300.0

type Values = NDArray[np.float64]


@cache
def source(season: str, seed: int, wet: bool = False, flow: float = FLOW) -> PuffSource:
    """Put a stack or a cooling tower into real weather."""
    weather = read_weather((LAND / f"{season}.csv").read_text(encoding="utf-8"))
    ground = float(weather.numbers[0, 0, 1])
    water = float(most_vapor(np.array([305.0]), np.array([99_000.0]))[0])
    outlet = Outlet(
        height=Meters(ground + (115 if wet else 150)),
        radius=Meters(27 if wet else 3),
        speed=MetersPerSecond(4 if wet else 15),
        temperature=Celsius(31.85 if wet else 130),
        water=water + 0.001 if wet else 0.0,
    )
    return PuffSource(
        outlet=outlet, flows={Particles.SMOKE: flow} if flow else {}, weather=weather, seed=seed
    )


def moment(one: PuffSource, share: float) -> Seconds:
    """Choose a moment between the two of its weather."""
    first, last = one.weather.moments
    return Seconds(float(first + share * (last - first)))


def course(one: PuffSource, share: float) -> Course:
    """Follow the mean way of a plume at such a moment."""
    return courses([one.outlet], [air_column(one.weather, moment(one, share))])[0]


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
@given(SEASONS, SEEDS, st.floats(0, 0.99), st.booleans(), st.floats(0.05, 2))
def test_a_film_runs_smoothly(season: str, seed: int, share: float, wet: bool, step: float) -> None:
    """Nothing jumps: what is where, and how wide, changes no faster than the wind blows."""
    one = source(season, seed, wet=wet)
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
