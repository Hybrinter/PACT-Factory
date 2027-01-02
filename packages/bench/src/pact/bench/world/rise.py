"""How the air from a stack rises, drifts, spreads and condenses (SIM-016).

A slice of the plume is followed on its way. It takes in air from outside, in three ways: because it
is faster than the wind, because the wind blows against its side, and because eddies tear at it. So
it slows down, cools and becomes as fast as the wind. Warm and moist air is lighter and rises, until
the air around it is as light. Water that the mixed air cannot hold becomes droplets, which one can
see. With more air from outside they vanish again.

The rise agrees with the formulas that Briggs fitted to real stacks: within 5% in evenly mixed air
and in calm air, and about 10% lower where a strong wind meets air that holds the plume down. A
plume that lies across the wind also has to push air aside that it does not take in, which slows its
rise.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pact.bench.world.weather import DRY_AIR, GRAVITY, AirColumn
from pact.common.contracts.units import Celsius, Meters, MetersPerSecond, Seconds, Unitless

LIFETIME = 3600.0
STEPS = 120
GROWTH = 0.12
LONGEST_STEP = 60.0
FINE_STEPS = 3000
GRID_STEP = 25.0
GRID_LEVELS = 320
WARMTH = 1005.0
LATENT = 2.5e6
LIGHTER_VAPOR = 0.61
VAPOR_MASS = 0.622
ICE_POINT = 273.15
MAGNUS = (611.2, 17.67, 243.5)
ROUNDS = 4
ALONG = 0.11
ACROSS = 0.45
PUSHED = 0.78
SLOWEST = 0.5
DROPLET_AREA = 226.0
PEAK = 2.0
RINGS = np.arange(0.05, 3.5, 0.1)
RING_WIDTH = 0.1
RICHNESS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
LEAST = 1e-30

type Values = NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True)
class Outlet:
    """Where a plume leaves a stack or a cooling tower, and what comes out.

    Attributes:
        height: Of its mouth, above the WGS84 ellipsoid.
        radius: Of the mouth.
        speed: Upwards.
        temperature: Of what comes out.
        water: The share of water in its mass, droplets included.
    """

    height: Meters
    radius: Meters
    speed: MetersPerSecond
    temperature: Celsius
    water: Unitless


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Course:
    """The mean way of a plume, by the time since a slice of it left the outlet.

    Attributes:
        ages: Since then, in seconds, rising from 0.
        places: How far it has come: meters to the east, to the north and above the ellipsoid. One
            row for each age.
        spreads: How wide it is, as the standard deviation to every side, in meters.
        droplet_spreads: The same for the droplets, which vanish first at the edge. One column for
            each of `RICHNESS`: clumps of the plume that hold so many times as much of what came
            out of the outlet as the mean. Young plumes have no clumps.
        droplet_areas: How much light droplets stop: square meters for each second in which the
            slice left the outlet, if all of it were as rich. The same axes.
    """

    ages: Values
    places: Values
    spreads: Values
    droplet_spreads: Values
    droplet_areas: Values


def most_vapor(temperatures: Values, pressures: Values) -> Values:
    """Find how much vapor air can hold over water (Magnus formula).

    Args:
        temperatures: In kelvins.
        pressures: In pascals.

    Returns:
        Shares of the mass of the air. Where water would boil, all of it can be vapor.
    """
    scale, slope, offset = MAGNUS
    warmth = temperatures - ICE_POINT
    pushes = np.minimum(scale * np.exp(slope * warmth / (warmth + offset)), pressures)
    held: Values = VAPOR_MASS * pushes / (pressures - (1 - VAPOR_MASS) * pushes)
    return held


def condensed(energies: Values, waters: Values, pressures: Values) -> tuple[Values, Values]:
    """Find how warm moist air becomes, and how much of its water turns into droplets.

    Args:
        energies: How much heat a kilogram holds, in joules, if all water in it is vapor. Droplets
            give off heat when they form.
        waters: The share of water in the mass, droplets included, up to 0.12.
        pressures: In pascals.

    Returns:
        Temperatures in kelvins, exact to 0.01, and the share of droplets in the mass.
    """
    scale, slope, offset = MAGNUS
    dry = energies / WARMTH
    pushes = np.maximum(waters, LEAST) * pressures / (VAPOR_MASS + (1 - VAPOR_MASS) * waters)
    power = np.log(pushes / scale)
    dew = np.minimum(ICE_POINT + offset * power / (slope - power), dry + LATENT / WARMTH * waters)
    temperatures = np.maximum(dry, dew)
    for _ in range(ROUNDS):
        held = most_vapor(temperatures, pressures)
        steepness = held * slope * offset / (temperatures - ICE_POINT + offset) ** 2
        surplus = temperatures - dry - LATENT / WARMTH * np.maximum(waters - held, 0)
        lower = temperatures - surplus / (1 + LATENT / WARMTH * steepness)
        temperatures = np.maximum(dry, lower)
    return temperatures, np.maximum(waters - most_vapor(temperatures, pressures), 0)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Surroundings:
    """The air outside of several plumes on even steps of height. The last axis is the plume.

    `table` holds pressure, temperature, vapor, the wind to the east and north, the typical speed of
    its eddies and their size. `floors` are the heights of the ground.
    """

    table: Values
    floors: Values

    def at(self, heights: Values) -> Values:
        """Read all columns of the table, each at the height of its plume."""
        steps = np.clip((heights - self.floors) / GRID_STEP, 0, GRID_LEVELS - 1.001)
        low, plumes = steps.astype(np.int64), np.arange(len(self.floors))
        share = steps - low
        return (1 - share) * self.table[:, low, plumes] + share * self.table[:, low + 1, plumes]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Slices:
    """One slice of each plume. Every value is an array with one value for each plume."""

    radii: Values
    speeds: Values
    temperatures: Values
    densities: Values


def _surroundings(columns: Sequence[AirColumn]) -> _Surroundings:
    """Put the air over each outlet on even steps of height."""
    steps = GRID_STEP * np.arange(GRID_LEVELS)
    tables = []
    for air in columns:
        eddying = np.cbrt(air.gusts**2 * air.lifts)
        known = (
            air.pressures,
            air.temperatures,
            air.vapors,
            air.easts,
            air.norths,
            eddying,
            air.eddies,
        )
        tables.append([np.interp(air.heights[0] + steps, air.heights, one) for one in known])
    return _Surroundings(
        table=np.moveaxis(np.array(tables), 0, -1),
        floors=np.array([air.heights[0] for air in columns]),
    )


def _density(pressures: Values, temperatures: Values, vapors: Values, droplets: Values) -> Values:
    """Weigh moist air, in kilograms per cubic meter."""
    dense: Values = pressures / (DRY_AIR * temperatures * (1 + LIGHTER_VAPOR * vapors - droplets))
    return dense


def _slices(state: Values, outside: Values) -> _Slices:
    """Find how wide, fast, warm and heavy the plumes are where they are now."""
    flow, motion, energy, water, height = state[0], state[1:4], state[4], state[5], state[8]
    speeds = np.maximum(np.linalg.norm(motion / flow, axis=0), SLOWEST)
    temperatures, droplets = condensed(energy / flow - GRAVITY * height, water / flow, outside[0])
    densities = _density(outside[0], temperatures, water / flow - droplets, droplets)
    return _Slices(
        radii=np.sqrt(flow / (np.pi * densities * speeds)),
        speeds=speeds,
        temperatures=temperatures,
        densities=densities,
    )


def _changes(state: Values, air: _Surroundings) -> Values:
    """Work out how fast the flows of mass, motion, energy and water change, and the place."""
    outside = air.at(state[8])
    pressure, warmth, vapor, *wind, eddying, eddies = outside
    here = _slices(state, outside)
    motion = state[1:4] / state[0]
    ahead = (wind[0] * motion[0] + wind[1] * motion[1]) / here.speeds
    aside = np.sqrt(np.maximum(wind[0] ** 2 + wind[1] ** 2 - ahead**2, 0))
    size = here.radii / 2 / eddies
    torn = 2 * eddying * np.minimum(np.cbrt(size), 1 / size)
    density = _density(pressure, warmth, vapor, np.zeros_like(vapor))
    inwards = ALONG * np.abs(here.speeds - ahead) + ACROSS * aside + torn
    taken = 2 * np.pi * here.radii * density * inwards * here.speeds
    lift = np.pi * here.radii**2 * GRAVITY * (density - here.densities) * here.speeds
    lift /= 1 + PUSHED * np.maximum(1 - (motion[2] / here.speeds) ** 2, 0)
    energy = WARMTH * warmth + GRAVITY * state[8]
    return np.stack(
        [taken, wind[0] * taken, wind[1] * taken, lift, energy * taken, vapor * taken, *motion]
    )


def _leaving(outlets: Sequence[Outlet], air: _Surroundings) -> Values:
    """Describe what comes out of each outlet, in the order that `_changes` uses."""
    known = [(one.height, one.radius, one.speed, one.temperature, one.water) for one in outlets]
    table: Values = np.array(known, dtype=np.float64).T
    heights, radii, speeds, celsius, water = table
    temperatures, pressures = celsius + ICE_POINT, air.at(heights)[0]
    droplets = np.maximum(water - most_vapor(temperatures, pressures), 0)
    flow = np.pi * radii**2 * speeds * _density(pressures, temperatures, water - droplets, droplets)
    energy = WARMTH * temperatures - LATENT * droplets + GRAVITY * heights
    none = np.zeros_like(flow)
    return np.stack(
        [flow, none, none, flow * speeds, flow * energy, flow * water, none, none, heights]
    )


def _droplets(ways: Values, air: _Surroundings) -> tuple[Values, Values, Values]:
    """Find how wide the plumes are, and how wide their droplets and how much light those stop.

    Plumes are mixed most at their edge. So every ring of them is mixed by itself, as if what came
    out of the outlet were spread like a bell curve, but nowhere richer than it came out. `ways` has
    the axes of `_changes`, with the age before the plume. All results have the axes age and plume,
    those for droplets `RICHNESS` before them. Clouds that were there before do not count.
    """
    outside = air.at(ways[8])
    here = _slices(ways, outside)
    pressure, warmth, vapor = outside[:3]
    spreads = here.radii / 2
    peaks = np.minimum(PEAK, ways[0] / ways[0, 0])
    radii, rich = RINGS[:, None, None, None], np.array(RICHNESS)[:, None, None]
    shares = (1 + (rich - 1) * (peaks - 1)) * peaks * np.exp(-(radii**2) / 2)
    shares = np.minimum(shares, ways[0] / ways[0, 0])
    extra = ways[4] / ways[0] - GRAVITY * ways[8] - WARMTH * warmth
    waters = vapor + shares * (ways[5] / ways[0] - vapor)
    found = condensed(WARMTH * warmth + shares * extra, waters, pressure)[1]
    floating = radii * np.maximum(found - condensed(WARMTH * warmth, vapor, pressure)[1], 0)
    amounts = floating.sum(axis=0) * RING_WIDTH
    bent = np.sum(floating * radii**2, axis=0) * RING_WIDTH / np.maximum(amounts, LEAST) / 2
    areas = DROPLET_AREA * here.densities * 2 * np.pi * spreads**2 * PEAK / peaks * amounts
    return spreads, spreads * np.sqrt(bent), areas * here.speeds


def _ages(start: Seconds) -> Values:
    """Choose short steps of time at first, compared with `start`, and then up to 90 s."""
    fine = float(start) * np.expm1(np.linspace(0, np.log1p(LIFETIME / float(start)), FINE_STEPS))
    effort = np.log1p(fine / float(start)) / GROWTH + fine / LONGEST_STEP
    return np.interp(np.linspace(0, effort[-1], STEPS + 1), effort, fine)


def courses(outlets: Sequence[Outlet], columns: Sequence[AirColumn]) -> tuple[Course, ...]:
    """Follow several plumes for an hour, as if the weather of the moment had always been there.

    Args:
        outlets: Where they start.
        columns: The air over each of them.

    Returns:
        The way of each.
    """
    air = _surroundings(columns)
    ages = np.stack(
        [_ages(Seconds(float(one.radius) / float(one.speed))) for one in outlets], axis=-1
    )
    states = [_leaving(outlets, air)]
    for step in np.diff(ages, axis=0):
        now = states[-1]
        first = _changes(now, air)
        second = _changes(now + step / 2 * first, air)
        third = _changes(now + step / 2 * second, air)
        last = _changes(now + step * third, air)
        states.append(now + step / 6 * (first + 2 * second + 2 * third + last))
    ways = np.stack(states, axis=1)
    spreads, widths, areas = _droplets(ways, air)
    return tuple(
        Course(
            ages=ages[:, one],
            places=ways[6:9, :, one].T,
            spreads=spreads[:, one],
            droplet_spreads=widths[..., one].T,
            droplet_areas=areas[..., one].T,
        )
        for one in range(len(outlets))
    )
