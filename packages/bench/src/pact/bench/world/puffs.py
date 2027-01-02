"""Plumes as puffs: where each puff of smoke or steam is at any moment (SIM-016).

A puff leaves the outlet every `SPACING` seconds and follows the mean way of the plume. Large eddies
push it aside, and its neighbors almost alike, so that the plume bends. Small eddies clump it: each
puff consists of a few smaller ones that turn about its middle. All of this follows from the moment
and a seed alone, so any moment can be drawn by itself, and a film of it runs smoothly.

Old puffs are large, so fewer of them do. Every second one fades out while the others take over what
it held. The weather is that of the record's moments. Between two of them, one way of the plume
turns evenly into the other.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from pact.bench.world.layers import Particles
from pact.bench.world.rise import LIFETIME, RICHNESS, Course, Outlet, courses
from pact.bench.world.smooth import blended
from pact.bench.world.weather import WeatherColumn, WeatherRecord, air_column
from pact.common.contracts.units import Meters, Seconds, Unitless

SPACING = 2.0
FULL_AGE = 160.0
FADING_AGE = 3200.0
PARTS = 4
PART_SIZE = 0.5
CLUMPS = 0.5
TURNING = 1.5
TURNING_START = 10.0
WAVES = 24
SHORTEST, LONGEST = 0.5, 40.0
BLOCK = 256
EVEN_LAYER = 0.29
LEAST_SHARE = 0.2
TYPICAL = 4.0
SLOWEST_FADING = 0.3
KINDS = tuple(Particles)

type Values = NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Puffs:
    """Clouds of particles, each densest in its middle. The first axis of every array is the puff.

    Attributes:
        centers: Meters to the east and north of the outlet, and above the ellipsoid.
        shapes: The covariance of each puff along the same three axes, in square meters.
        areas: How much light the particles of each puff stop at 550 nm, in square meters. One
            column for each of `Particles`.
    """

    centers: Values
    shapes: Values
    areas: Values


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PuffSource:
    """A stack or cooling tower that emits a plume without a break.

    Attributes:
        outlet: Where the plume leaves it, and how.
        ground: The height of the ground there, above the ellipsoid.
        flows: For smoke, soot and dust, how much light the particles stop that come out in one
            second, in square meters at 550 nm. Droplets follow from the weather.
        weather: At this place.
        seed: Decides its eddies. No two sources should share one.
    """

    outlet: Outlet
    ground: Meters
    flows: Mapping[Particles, Unitless]
    weather: WeatherRecord
    seed: int


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Eddies:
    """Large eddies around one plume, as waves in the time when a puff leaves the outlet.

    `speeds` tells how fast each wave pushes, `rhythms` how fast it changes from puff to puff and
    `fading` how fast it changes for the same puff, in radians per second. `phases` tells where it
    begins. The axes are direction (east, north, up) and wave.
    """

    speeds: Values
    rhythms: Values
    fading: Values
    phases: Values

    def pushed(self, releases: Values, ages: Values) -> Values:
        """Find how far eddies have carried some puffs, in meters to the east, north and up."""
        start = releases[:, None, None] * self.rhythms + self.phases
        way = (np.sin(start + ages[:, None, None] * self.fading) - np.sin(start)) / self.fading
        moved: Values = np.sum(self.speeds * way, axis=-1)
        return moved


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Hour:
    """A plume in the weather of one entry of its record, which is valid at `starts`."""

    starts: Unitless
    course: Course
    eddies: _Eddies


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Flow:
    """A plume at one moment between two entries: its mean way, and eddies that take turns."""

    course: Course
    air: WeatherColumn
    hours: tuple[_Hour, ...]
    share: Unitless

    def centers(self, releases: Values, ages: Values) -> Values:
        """Find the middle of some puffs."""
        ways = [np.interp(ages, self.course.ages, one) for one in self.course.places.T]
        mean = np.column_stack(ways)
        here = mean.copy()
        turn = float(self.share) * np.pi / 2
        for hour, weight in zip(self.hours, (np.cos(turn), np.sin(turn)), strict=True):
            here += weight * hour.eddies.pushed(releases - float(hour.starts), ages)
        here[:, 2] = _turned_back(here[:, 2], mean[:, 2], self.air)
        return here


def _turned_back(heights: Values, mean: Values, air: WeatherColumn) -> Values:
    """Keep air between the ground and the ceiling, or the mean height if that is above it."""
    floor = float(air.heights[0])
    thick = np.maximum(float(air.ceiling), mean) - floor
    kept: Values = floor + thick - np.abs(np.mod(heights - floor, 2 * thick) - thick)
    return kept


def _eddies(course: Course, air: WeatherColumn, seed: tuple[int, int]) -> _Eddies:
    """Draw the eddies at the height where a plume travels."""
    height = course.places[len(course.ages) * 3 // 4, 2]
    gust, lift, size, east, north = (
        float(np.interp(height, air.heights, one))
        for one in (air.gusts, air.lifts, air.eddies, air.easts, air.norths)
    )
    chance = np.random.default_rng(seed)
    lengths = size * np.geomspace(SHORTEST, LONGEST, WAVES)
    share = (lengths / size) ** (2 / 3) / (1 + (lengths / size / TYPICAL) ** 2)
    strengths = np.array([gust, gust, lift])[:, None]
    return _Eddies(
        speeds=strengths * np.sqrt(2 * share / share.sum()),
        rhythms=2 * np.pi * np.hypot(np.hypot(east, north), gust) / lengths * np.ones((3, 1)),
        fading=(SLOWEST_FADING + np.abs(chance.normal(size=(3, WAVES))))
        * (2 * np.pi * strengths / lengths),
        phases=chance.uniform(0, 2 * np.pi, size=(3, WAVES)),
    )


@lru_cache(maxsize=64)
def _ways(
    outlet: Outlet, ground: Meters, weather: WeatherRecord, after: int
) -> tuple[tuple[Seconds, WeatherColumn, Course], ...]:
    """Follow a plume in the weather of one entry of its record and of the one before.

    Each comes with its moment and its air. Equal stacks in the same weather share them.
    """
    moments = [Seconds(float(one)) for one in weather.moments[after - 1 : after + 1]]
    columns = [air_column(weather, one, ground) for one in moments]
    return tuple(zip(moments, columns, courses([outlet, outlet], columns), strict=True))


@lru_cache(maxsize=256)
def _hours(source: PuffSource, after: int) -> tuple[_Hour, ...]:
    """Draw the eddies around a plume in the weather of one entry and of the one before."""
    return tuple(
        _Hour(
            starts=float(starts),
            course=course,
            eddies=_eddies(course, air, (source.seed, int(float(starts)))),
        )
        for starts, air, course in _ways(source.outlet, source.ground, source.weather, after)
    )


@lru_cache(maxsize=1024)
def _chances(seed: int, block: int) -> Values:
    """Draw the numbers that shape some puffs. Axes: puff, part and number."""
    return np.random.default_rng([seed, block]).normal(size=(BLOCK, PARTS, 7))


def _leaving(moment: Seconds) -> tuple[NDArray[np.int64], Values, Values]:
    """List the puffs that count now, for how many seconds each stands, and how far they are apart.

    The newest one has not left yet and begins to count.
    """
    newest = int(np.floor(float(moment) / SPACING + 0.5))
    each = newest - np.arange(int(LIFETIME / SPACING))
    ages = float(moment) - SPACING * each
    octaves = np.log2(np.maximum(ages / FULL_AGE, 1))
    level = octaves.astype(np.int64)
    step, fade = 2**level, octaves - level
    weights = step * np.where(each % (2 * step) == 0, 1 + fade, 1 - fade)
    weights *= np.clip(ages / SPACING + 0.5, 0, 1)
    weights *= np.clip((LIFETIME - ages) / (LIFETIME - FADING_AGE), 0, 1)
    keeps = (each % step == 0) & (weights > 0)
    return each[keeps], SPACING * weights[keeps], SPACING * 2 ** octaves[keeps]


def _flow(source: PuffSource, moment: Seconds) -> _Flow:
    """Mix what the two entries of the weather around a moment make of a plume."""
    air, moments = air_column(source.weather, moment, source.ground), source.weather.moments
    after = max(int(np.searchsorted(moments, float(moment))), 1)
    share = (float(moment) - moments[after - 1]) / (moments[after] - moments[after - 1])
    hours = _hours(source, after)
    first, last = (hour.course for hour in hours)
    course = Course(
        ages=first.ages,
        places=(1 - share) * first.places + share * last.places,
        spreads=(1 - share) * first.spreads + share * last.spreads,
        droplet_spreads=(1 - share) * first.droplet_spreads + share * last.droplet_spreads,
        droplet_areas=(1 - share) * first.droplet_areas + share * last.droplet_areas,
    )
    return _Flow(course=course, air=air, hours=hours, share=share)


def _drawn(seed: int, each: NDArray[np.int64]) -> Values:
    """Look up the numbers that shape some puffs. Axes: puff, part and number."""
    blocks, rows = np.divmod(each, BLOCK)
    known = {int(block): _chances(seed, int(block)) for block in np.unique(blocks)}
    return np.array([known[int(one)][row] for one, row in zip(blocks, rows, strict=True)])


def puffs_at(source: PuffSource, moment: Seconds) -> Puffs:
    """Find every puff of a plume at one moment.

    Args:
        source: Of the plume.
        moment: In true UTC.

    Returns:
        First the puffs of droplets, and then those of everything else, without those that stop no
        light.

    Raises:
        ValueError: If the weather is not known at this moment, or not for ground of this height.

    Defaults:
        Kinds of particles that are missing in `flows` do not come out of the outlet.
    """
    flow = _flow(source, moment)
    course, air = flow.course, flow.air
    each, weights, spacings = _leaving(moment)
    releases = SPACING * each.astype(np.float64)
    ages = np.maximum(float(moment) - releases, 0)
    centers = flow.centers(releases, ages)
    before, behind = (
        flow.centers(releases + aside, np.maximum(ages - aside, 0))
        for aside in (spacings / 2, -spacings / 2)
    )
    apart = (behind - before) / 2
    chances = _drawn(source.seed, each)
    turned = TURNING * np.log1p(ages / TURNING_START)[:, None, None]
    aside = np.cos(turned) * chances[..., :3] + np.sin(turned) * chances[..., 3:6]
    clumps = np.exp(CLUMPS * chances[..., 6] - CLUMPS**2 / 2)
    axes, wanted = (course.ages, np.array(RICHNESS)), (ages[:, None], clumps)
    dry = np.array([[float(source.flows.get(kind, 0))] for kind in KINDS])
    wet = np.array([[float(kind is Particles.DROPLETS)] for kind in KINDS])
    thick = np.maximum(float(air.ceiling), centers[:, 2]) - float(air.heights[0])
    whole = np.repeat(np.interp(ages, course.ages, course.spreads)[:, None], PARTS, axis=1)
    found = []
    for wide, areas in (
        (
            np.maximum(blended(course.droplet_spreads, axes, wanted), LEAST_SHARE * whole),
            blended(course.droplet_areas, axes, wanted)[..., None] * wet[:, 0],
        ),
        (whole, clumps[..., None] * dry[:, 0]),
    ):
        places = centers[:, None] + np.sqrt(1 - PART_SIZE**2) * wide[..., None] * aside
        places[..., 2] = _turned_back(places[..., 2], centers[:, None, 2], air)
        tall = np.minimum(PART_SIZE * wide, EVEN_LAYER * thick[:, None])
        sizes = np.stack([PART_SIZE * wide, PART_SIZE * wide, tall], axis=-1)
        shapes = apart[:, None, :, None] * apart[:, None, None, :] + sizes[..., None] ** 2 * np.eye(
            3
        )
        some = areas.sum(axis=-1) > 0
        found.append((places[some], shapes[some], (areas * weights[:, None, None] / PARTS)[some]))
    centers, shapes, areas = (np.concatenate(one) for one in zip(*found, strict=True))
    return Puffs(centers=centers, shapes=shapes, areas=areas)
