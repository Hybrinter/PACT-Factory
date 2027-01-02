"""Plumes as puffs: where each puff of smoke or steam is at any moment (SIM-016).

A puff leaves the outlet every `SPACING` seconds and follows the mean way of the plume. Large eddies
push it aside, and its neighbors almost alike, so that the plume bends. Small eddies clump it: each
puff consists of a few smaller ones that turn about its middle. All of this follows from the moment
and a seed alone, so any moment can be drawn by itself, and a film of it runs smoothly.

Old puffs are large, so fewer of them do. Every second one fades out while the others take over what
it held.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

from pact.bench.world.layers import Particles
from pact.bench.world.rise import LIFETIME, Course
from pact.bench.world.weather import AirColumn
from pact.common.contracts.units import Seconds, Unitless

SPACING = 2.0
FULL_AGE = 160.0
PARTS = 4
PART_SIZE = 0.5
CLUMPS = 0.5
TURNING = 1.5
TURNING_START = 10.0
WAVES = 24
SHORTEST, LONGEST = 0.5, 40.0
BLOCK = 256
MIXED = 0.47
TYPICAL = 4.0
SLOWEST_FADING = 0.3
STRETCH = 1.0

type Values = NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Puffs:
    """Clouds of particles, each densest in the middle like a bell curve. The first axis is the puff.

    Attributes:
        centers: Meters to the east and north of the outlet, and above the ellipsoid.
        shapes: The covariance of each puff along the same three axes, in square meters.
        areas: How much light the particles of each puff stop at 550 nm, in square meters.
    """

    centers: Values
    shapes: Values
    areas: Values


@lru_cache(maxsize=256)
def _chances(seed: int, block: int) -> Values:
    """Draw the numbers that shape some puffs. Axes: puff, part and number."""
    return np.random.default_rng([seed, block]).normal(size=(BLOCK, PARTS, 7))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Eddies:
    """Large eddies in the air around one plume, as waves in the time when a puff leaves the outlet.

    Axes of all arrays but the first: direction (east, north, up) and wave.

    Attributes:
        seed: Decides the shape of every single puff.
        speeds: How fast each wave pushes, in meters per second.
        rhythms: How fast it changes from puff to puff, in radians per second.
        fading: How fast it changes for the same puff, in radians per second.
        phases: Where it begins, in radians.
    """

    seed: int
    speeds: Values
    rhythms: Values
    fading: Values
    phases: Values

    def pushed(self, releases: Values, ages: Values) -> Values:
        """Find how far eddies have carried some puffs away from the mean way.

        Args:
            releases: When they left the outlet, in seconds.
            ages: How long ago that was.

        Returns:
            Meters to the east, north and up, one row for each puff.
        """
        start = releases[:, None, None] * self.rhythms + self.phases
        way = (np.sin(start + ages[:, None, None] * self.fading) - np.sin(start)) / self.fading
        moved: Values = np.sum(self.speeds * way, axis=-1)
        return moved


def eddies_around(course: Course, air: AirColumn, seed: int) -> Eddies:
    """Draw the eddies at the height where a plume travels.

    Args:
        course: Its mean way.
        air: Around it.
        seed: Two plumes need different ones.

    Returns:
        Eddies for as long as the plume is watched. They should not be drawn again when the weather
        changes a little, because the plume would jump.
    """
    height = course.places[len(course.ages) * 3 // 4, 2]
    gust, lift, size, east, north = (
        float(np.interp(height, air.heights, one))
        for one in (air.gusts, air.lifts, air.eddies, air.easts, air.norths)
    )
    chance = np.random.default_rng(seed)
    lengths = size * np.geomspace(SHORTEST, LONGEST, WAVES)
    share = (lengths / size) ** (2 / 3) / (1 + (lengths / size / TYPICAL) ** 2)
    strengths = np.array([gust, gust, lift])[:, None]
    lives = lengths / (2 * np.pi * strengths)
    return Eddies(
        seed=seed,
        speeds=strengths * np.sqrt(2 * share / share.sum()),
        rhythms=2 * np.pi * max(float(np.hypot(east, north)), gust) / lengths * np.ones((3, 1)),
        fading=(SLOWEST_FADING + np.abs(chance.normal(size=(3, WAVES)))) / lives,
        phases=chance.uniform(0, 2 * np.pi, size=(3, WAVES)),
    )


def _leaving(moment: Seconds) -> tuple[NDArray[np.int64], Values, Values]:
    """List the puffs that count now, how many each stands for, and the time between two of them."""
    each = int(float(moment) // SPACING) - np.arange(int(LIFETIME // SPACING))
    octaves = np.log2(np.maximum((float(moment) - SPACING * each) / FULL_AGE, 1))
    level = octaves.astype(np.int64)
    step, fade = 2**level, octaves - level
    weights = step * np.where(each % (2 * step) == 0, 1 + fade, 1 - fade)
    keeps = each % step == 0
    return each[keeps], weights[keeps], SPACING * 2 ** octaves[keeps]


def _centers(course: Course, eddies: Eddies, releases: Values, moment: Seconds) -> Values:
    """Find the middle of some puffs, which the ground throws back."""
    ages = np.maximum(float(moment) - releases, 0)
    mean = np.stack([np.interp(ages, course.ages, one) for one in course.places.T], axis=-1)
    return mean + eddies.pushed(releases, ages)


def puffs_at(
    moment: Seconds,
    course: Course,
    air: AirColumn,
    eddies: Eddies,
    flows: Mapping[Particles, Unitless],
) -> Mapping[Particles, Puffs]:
    """Find every puff of a plume at one moment.

    Args:
        moment: Counted like the time for which `eddies` was drawn.
        course: The mean way of the plume in the weather of this moment.
        air: Around it.
        eddies: Around it.
        flows: For smoke, soot and dust, how much light the particles stop that leave the outlet in
            one second, in square meters at 550 nm.

    Returns:
        The puffs of every kind of particles in the plume, droplets included.
    """
    each, weights, spacings = _leaving(moment)
    releases = SPACING * each
    ages = float(moment) - releases
    centers = _centers(course, eddies, releases, moment)
    ends = [_centers(course, eddies, releases + sign * spacings / 2, moment) for sign in (-1, 1)]
    apart = (ends[1] - ends[0]) / 2
    blocks, rows = np.divmod(each, BLOCK)
    known = {int(block): _chances(eddies.seed, int(block)) for block in np.unique(blocks)}
    chances = np.array([known[int(one)][row] for one, row in zip(blocks, rows, strict=True)])
    turned = TURNING * np.log1p(ages / TURNING_START)[:, None, None]
    aside = np.cos(turned) * chances[..., :3] + np.sin(turned) * chances[..., 3:6]
    clumps = np.exp(CLUMPS * chances[..., 6] - CLUMPS**2 / 2) / PARTS
    floor = air.heights[0]
    tallest = MIXED * float(air.ceiling - floor)
    found = {}
    wanted = {
        **{
            kind: (course.spreads, float(flow) * np.ones_like(course.ages))
            for kind, flow in flows.items()
        },
        Particles.DROPLETS: (course.droplet_spreads, course.droplet_areas),
    }
    for kind, (spreads, areas) in wanted.items():
        wide = np.interp(ages, course.ages, spreads)
        tall = np.minimum(wide, np.maximum(tallest, course.spreads[0]))
        sizes = np.stack([wide, wide, tall], axis=-1)
        places = centers[:, None] + np.sqrt(1 - PART_SIZE**2) * sizes[:, None] * aside
        places[..., 2] = floor + np.abs(places[..., 2] - floor)
        shapes = (
            apart[:, :, None] * apart[:, None, :] * STRETCH
            + np.eye(3) * (PART_SIZE * sizes[:, None]) ** 2
        )
        stopped = np.interp(ages, course.ages, areas) * SPACING * weights
        some = stopped > 0
        found[kind] = Puffs(
            centers=places[some].reshape(-1, 3),
            shapes=np.repeat(shapes[some], PARTS, axis=0),
            areas=(stopped[some, None] * clumps[some]).ravel(),
        )
    return found
