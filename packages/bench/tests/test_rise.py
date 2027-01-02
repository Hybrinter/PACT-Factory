"""Tests of how plumes rise, drift and condense, against known formulas and simple limits."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.world import rise
from pact.bench.world.rise import (
    DROPLET_AREA,
    LATENT,
    LIFETIME,
    RICHNESS,
    STEPS,
    WARMTH,
    Course,
    Outlet,
    condensed,
    courses,
)
from pact.bench.world.weather import (
    GRAVITY,
    WeatherColumn,
    air_column,
    most_vapor,
    read_weather,
)
from pact.common.contracts.units import Celsius, Meters, MetersPerSecond, Seconds

GROUND = 200.0
LAPSE = GRAVITY / WARMTH
EVEN = RICHNESS.index(1)
STACK = Outlet(
    height=Meters(GROUND + 150),
    radius=Meters(3),
    speed=MetersPerSecond(15),
    temperature=Celsius(130),
    water=0.0,
)

type Values = NDArray[np.float64]


def air(
    wind: tuple[float, float], holding: float = 0, moist: float = 0, stir: float = 0
) -> WeatherColumn:
    """Make air that gets warmer with height by `holding`, compared with mixed air, per meter.

    `moist` is the share of the vapor that it could hold.
    """
    above = np.arange(0, 9001, 50.0)
    temperatures = 288 - (LAPSE - holding) * above
    weights = np.cumsum(np.append(0, 50 * GRAVITY / (287.05 * temperatures[1:])))
    full = np.ones_like(above)
    pressures = 101_325 * np.exp(-weights)
    return WeatherColumn(
        ceiling=Meters(GROUND + 9000),
        heights=GROUND + above,
        pressures=pressures,
        temperatures=temperatures,
        vapors=moist * most_vapor(temperatures, pressures),
        easts=wind[0] * full,
        norths=wind[1] * full,
        gusts=stir * full,
        lifts=stir * full,
        eddies=100 * full,
    )


def follow(outlet: Outlet, outside: WeatherColumn) -> Course:
    """Follow one plume."""
    return courses([outlet], [outside])[0]


def buoyancy(outlet: Outlet) -> float:
    """Work out the flow of lift as Briggs does, in air of 286.5 kelvins at the mouth.

    Vapor weighs 0.622 times as much as air.
    """
    lighter = 1 + (1 / 0.622 - 1) * float(outlet.water)
    share = 1 - (288 - LAPSE * 150) / (float(outlet.temperature) + 273.15) / lighter
    return GRAVITY * float(outlet.speed) * float(outlet.radius) ** 2 * share


OUTLETS = st.builds(
    replace,
    st.just(STACK),
    radius=st.floats(1.5, 6).map(Meters),
    speed=st.floats(8, 25).map(MetersPerSecond),
    temperature=st.floats(100, 200).map(Celsius),
    water=st.floats(0, 0.03),
)


def test_smoke_and_steam_together() -> None:
    """Compare two plumes in different winds with a run at four times the time resolution."""
    steam = replace(STACK, temperature=Celsius(55), water=0.1)
    smoke, wet = courses(
        [STACK, steam], [air((5, -3), 0.01, stir=0.7), air((4, 2), 0.006, moist=0.9)]
    )
    assert smoke.places[-1] == pytest.approx([17991, -10795, 420.2], rel=0.001)
    assert smoke.spreads[-1] == pytest.approx(703.15, rel=0.001)
    assert not smoke.droplet_areas.any()
    assert wet.places[-1] == pytest.approx([14371, 7186, 492.8], rel=0.001)
    assert np.interp(60, wet.ages, wet.droplet_areas[:, EVEN]) == pytest.approx(239.3, rel=0.01)
    assert np.interp(60, wet.ages, wet.droplet_spreads[:, EVEN]) == pytest.approx(9.82, rel=0.01)


@settings(max_examples=10, deadline=None)
@given(OUTLETS, st.floats(3, 12), st.floats(0, 6.28))
def test_plumes_in_mixed_air_follow_the_two_thirds_law(
    outlet: Outlet, speed: float, bearing: float
) -> None:
    """Briggs: 1.6 F^(1/3) x^(2/3) / u, and half as wide as high. They go where the wind goes."""
    wind = speed * math.cos(bearing), speed * math.sin(bearing)
    course = follow(outlet, air(wind))
    away = np.hypot(course.places[:, 0], course.places[:, 1])
    far = (away > 500) & (away < 2000)
    risen = course.places[far, 2] - float(outlet.height)
    assert risen == pytest.approx(
        1.6 * buoyancy(outlet) ** (1 / 3) * away[far] ** (2 / 3) / speed, rel=0.15
    )
    assert 2 * course.spreads[far] == pytest.approx(0.49 * risen, rel=0.2)
    ways = course.places[far, :2] / away[far, None]
    assert ways == pytest.approx(np.array([wind]) / speed * np.ones_like(ways), abs=1e-6)
    assert np.diff(away[far]) / np.diff(course.ages[far]) == pytest.approx(speed, rel=0.05)


@settings(max_examples=10, deadline=None)
@given(OUTLETS, st.floats(0.005, 0.03))
def test_plumes_in_calm_air_stop_where_it_is_as_light(outlet: Outlet, holding: float) -> None:
    """Briggs: 4 F^(1/4) s^(-3/8), and then they stay."""
    course = follow(outlet, air((0, 0), holding))
    steadiness = GRAVITY / (288 - LAPSE * 150) * holding
    late = course.ages > 1500
    expected = 4 * buoyancy(outlet) ** 0.25 * steadiness**-0.375
    found = course.places[late, 2].mean() - float(outlet.height)
    assert found == pytest.approx(expected, rel=0.15)
    assert np.hypot(course.places[:, 0], course.places[:, 1]).max() < 1e-6


@settings(max_examples=10, deadline=None)
@given(OUTLETS, st.floats(4, 12), st.floats(0.005, 0.03))
def test_wind_keeps_plumes_lower(outlet: Outlet, speed: float, holding: float) -> None:
    """Briggs: 2.6 (F / u s)^(1/3) in air that holds them down. Ours stay a little lower."""
    course = follow(outlet, air((speed, 0), holding))
    steadiness = GRAVITY / (288 - LAPSE * 150) * holding
    expected = 2.6 * (buoyancy(outlet) / speed / steadiness) ** (1 / 3)
    late = course.ages > 1500
    assert 0.75 < (course.places[late, 2].mean() - float(outlet.height)) / expected < 1.05


@settings(max_examples=10, deadline=None)
@given(st.floats(0.3, 1.5), st.floats(3, 12))
def test_eddies_spread_old_plumes(stir: float, speed: float) -> None:
    """Once a plume is wider than the eddies, its square grows evenly with time."""
    same = replace(STACK, temperature=Celsius(288 - LAPSE * 150 - 273.15))
    course = follow(same, air((speed, 0), stir=stir))
    wide = course.spreads > 150
    growth = np.diff(course.spreads[wide] ** 2) / np.diff(course.ages[wide])
    assert wide.sum() > 10
    assert growth == pytest.approx(2 * stir * 100, rel=0.35)
    assert course.ages[0] == 0
    assert course.ages[-1] == pytest.approx(LIFETIME)


@settings(max_examples=10, deadline=None)
@given(OUTLETS, st.floats(0, 12), st.floats(0, 0.03))
def test_finer_steps_change_nothing(outlet: Outlet, speed: float, holding: float) -> None:
    """Steps are short while a plume is young, and never longer than 100 seconds."""
    outside = air((speed, 0.5), holding)
    course = follow(outlet, outside)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rise, "STEPS", 4 * STEPS)
        fine = follow(outlet, outside)
    assert course.ages == pytest.approx(fine.ages[::4], rel=0.01)
    assert course.places.shape == (STEPS + 1, 3)
    for one, other in zip(course.places.T, fine.places[::4].T, strict=True):
        assert one == pytest.approx(other, rel=0.02, abs=5)
    steps = np.diff(course.ages)
    assert steps[0] < 0.2 * float(outlet.radius) / float(outlet.speed)
    assert (np.diff(steps) > 0).all()
    assert 30 < steps[-1] < 100


@settings(max_examples=12, deadline=None)
@given(st.one_of(st.floats(20, 7000), st.floats(8100, 8800)), st.floats(-1, 1))
def test_plumes_feel_the_wind_of_their_own_height(above: float, bend: float) -> None:
    """Here the wind grows by 1 m/s every 200 m. Above 8 km, it counts as the one there."""
    calm = air((0, 0), 0.02)
    steps = calm.heights - GROUND
    sheared = replace(calm, easts=steps / 200, norths=2 + 2 * np.sin(steps / 2000 + bend))
    counted = min(above, 7975)
    still = replace(
        STACK,
        height=Meters(GROUND + above),
        speed=MetersPerSecond(0.5),
        radius=Meters(1),
        temperature=Celsius(288 - (LAPSE - 0.02) * counted - 273.15),
    )
    course = follow(still, sheared)
    speeds = np.diff(course.places[-2:], axis=0)[0] / np.diff(course.ages[-2:])
    assert course.places[:, 2] == pytest.approx(float(still.height), abs=6)
    assert speeds[0] == pytest.approx(counted / 200, rel=0.05, abs=0.05)
    assert speeds[1] == pytest.approx(2 + 2 * math.sin(counted / 2000 + bend), rel=0.05, abs=0.05)


@given(st.floats(210, 420), st.floats(0, 0.12), st.floats(50_000, 105_000))
def test_droplets_hold_what_air_cannot(warmth: float, water: float, push: float) -> None:
    """Heat is neither made nor lost, and droplets only float in air full of vapor."""
    energy = WARMTH * np.array([warmth])
    temperatures, droplets = condensed(energy, np.array([water]), np.array([push]))
    held = most_vapor(temperatures, np.array([push]))[0]
    assert WARMTH * temperatures - LATENT * droplets == pytest.approx(energy, rel=1e-4)
    assert droplets[0] >= 0
    assert droplets[0] + held == pytest.approx(max(water, held), rel=1e-9)
    assert temperatures[0] >= warmth - 1e-9


@pytest.mark.parametrize(
    ("celsius", "grams"), [(0, 3.77), (10, 7.61), (20, 14.5), (30, 26.4), (120, 1000)]
)
def test_warm_air_holds_more_vapor(celsius: float, grams: float) -> None:
    """Shares of the mass of moist air at 1013 hPa, from tables. Boiling water has no limit."""
    held = most_vapor(np.array([celsius + 273.15]), np.array([101_325.0]))
    assert 1000 * held[0] == pytest.approx(grams, rel=0.01)


@settings(max_examples=10, deadline=None)
@given(st.floats(0.5, 3), st.floats(3, 12))
def test_fog_from_a_stack_stays_in_moist_air(extra: float, speed: float) -> None:
    """In air that is full of vapor, no droplet vanishes while the plume still rises."""
    warmth = np.array([288 - LAPSE * 150])
    push = np.array([101_325 * math.exp(-150 * GRAVITY / 287.05 / 287.3)])
    full = float(most_vapor(warmth, push)[0])
    water = full + extra / 1000
    fog = replace(STACK, temperature=Celsius(float(warmth[0]) - 273.15), water=water)
    course = follow(fog, air((speed, 0), holding=LAPSE, moist=1))
    flow = math.pi * 9 * 15 * float(push[0]) / 287.05 / float(warmth[0])
    out = DROPLET_AREA * flow * extra / 1000
    assert course.droplet_areas[0] == pytest.approx(out, rel=0.02)
    early = (course.ages > 1) & (course.ages < 3)
    assert (course.droplet_areas[early, EVEN] > 0.98 * out).all()
    young = course.ages < 90
    areas = course.droplet_areas[young]
    ratios = areas / areas[:, EVEN, None]
    assert ratios[0] == pytest.approx(1, rel=0.01)
    late = course.ages[young] > 30
    assert ratios[late] == pytest.approx(np.tile(RICHNESS, (int(late.sum()), 1)), rel=0.1)
    fresh = (course.ages[young] > 0.1) & (course.ages[young] < 0.5)
    assert ((ratios[fresh, -1] > 1.2) & (ratios[fresh, -1] < 3)).all()
    assert course.droplet_spreads[0] == pytest.approx(1.5, rel=0.02)


@settings(max_examples=10, deadline=None)
@given(st.floats(25, 45), st.floats(0, 0.08), st.floats(1, 2))
def test_vapor_lifts_and_droplets_weigh(celsius: float, water: float, speed: float) -> None:
    """At first, moist air moves like dry air that weighs as much."""
    warmth = celsius + 273.15
    vapor = min(water, float(most_vapor(np.array([warmth]), np.array([99_500.0]))[0]))
    alike = warmth * (1 + (1 / 0.622 - 1) * vapor - (water - vapor)) - 273.15
    slow = replace(STACK, speed=MetersPerSecond(speed))
    moist, dry = (
        follow(replace(slow, temperature=Celsius(warm), water=wet), air((0, 0)))
        for warm, wet in ((celsius, water), (alike, 0.0))
    )
    early = moist.ages < 1
    risen = moist.places[early, 2] - float(STACK.height)
    assert risen == pytest.approx(dry.places[early, 2] - float(STACK.height), rel=0.01)


@settings(max_examples=10, deadline=None)
@given(st.floats(20, 60), st.floats(3, 12), st.floats(0.1, 0.9))
def test_steam_vanishes_sooner_in_drier_air(celsius: float, speed: float, moist: float) -> None:
    """The last droplets float in the middle, and in rich clumps. Dry smoke never has any."""
    push = np.array([99_500.0])
    water = float(most_vapor(np.array([celsius + 273.15]), push)[0])
    steam = replace(STACK, temperature=Celsius(celsius), water=water)
    wetter, drier = courses(
        [steam, steam], [air((speed, 0), 0.006, moist=share) for share in (moist, moist / 2)]
    )
    even = wetter.droplet_areas[:, EVEN]
    assert (even >= drier.droplet_areas[:, EVEN] - 1e-9).all()
    assert wetter.droplet_areas.max() > 0
    last = np.flatnonzero(even > 0)[-1]
    assert 0 < wetter.droplet_spreads[last, EVEN] < wetter.spreads[last]
    twice = wetter.droplet_areas[:, RICHNESS.index(2)]
    assert np.flatnonzero(twice > 0)[-1] >= last
    assert wetter.droplet_areas[-1] == pytest.approx(0, abs=1e-6)
    assert follow(replace(steam, water=0.0), air((speed, 0))).droplet_areas.max() == 0


LAND = Path(__file__).parent / "land"


@settings(max_examples=10, deadline=None)
@given(st.floats(0, 3600), st.floats(50, 60), st.sampled_from([105.0, 160.0, 260.0]))
def test_real_steam_is_seen_in_winter(passed: float, celsius: float, ground: float) -> None:
    """On a cold moist morning, the steam of a washed stack reaches hundreds of meters.

    So it does in the valley, which lies 150 m below the smooth ground of the weather model.
    """
    lengths = []
    for name in ("winter.csv", "summer.csv"):
        record = read_weather((LAND / name).read_text(encoding="utf-8"))
        outside = air_column(record, Seconds(float(record.moments[0]) + passed), Meters(ground))
        water = most_vapor(np.array([celsius + 273.15]), np.array([98_000.0]))
        steam = replace(
            STACK,
            height=Meters(ground + 150),
            temperature=Celsius(celsius),
            water=float(water[0]),
        )
        course = follow(steam, outside)
        away = np.hypot(course.places[:, 0], course.places[:, 1])
        lengths.append(away[course.droplet_areas[:, EVEN] > 50].max(initial=0))
    assert lengths[0] > 200
    assert lengths[1] < 60


@settings(max_examples=12, deadline=None)
@given(st.floats(-150, 900), st.floats(0, 1), st.floats(50, 200))
def test_air_does_not_rise_by_itself(higher: float, share: float, mouth: float) -> None:
    """Outside air from a stack stays low, in a valley and on a hill, where it may be foggy.

    If that fog were more than the air can hold, its heat would lift it by up to 2,300 m.
    """
    record = read_weather((LAND / "winter.csv").read_text(encoding="utf-8"))
    first, last = record.moments
    ground = float(record.numbers[0, 0, 1]) + higher
    outside = air_column(record, Seconds(float(first + share * (last - first))), Meters(ground))
    height = ground + mouth
    warmth, vapor = (
        float(np.interp(height, outside.heights, one))
        for one in (outside.temperatures, outside.vapors)
    )
    plain = Outlet(
        height=Meters(height),
        radius=Meters(3),
        speed=MetersPerSecond(0.5),
        temperature=Celsius(warmth - 273.15),
        water=vapor,
    )
    risen = follow(plain, outside).places[:, 2] - height
    assert np.abs(risen).max() < 300
