"""The simulated Earth with plumes: seen against the ground, and with their shadow on it (SIM-004).

The light of a pixel comes from the air above the plume, from the plume in the light of Sun, sky and
ground, and from what shines through it. All plumes in front of a pixel count as one layer at their
mean height. Hills hide plumes, and plumes rise over hills.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from typing import override

import numpy as np
from numpy.typing import NDArray

from pact.bench.world.air import LEVEL_STEP, NARROW_BANDS, sun_at
from pact.bench.world.blots import Blots, heights_of, together
from pact.bench.world.earth import PIXELS_AT_ONCE, ClearEarth, EarthLight, Lighting, nodes_of
from pact.bench.world.layers import LOWEST, Particles, layer_tables
from pact.bench.world.puffs import Puffs, PuffSource, puffs_at
from pact.bench.world.scene import (
    ImagePlaces,
    Light,
    Optics,
    PlumeTruth,
    Scene,
    TruePlume,
    TrueView,
)
from pact.bench.world.sightlines import compass, earth_places, geodetic, pixels_of, places_at
from pact.bench.world.smooth import Smooth, blended, smoothed
from pact.bench.world.terrain import METERS_PER_DEGREE, Terrain, heights_on
from pact.bench.world.veils import Veils, veils_over
from pact.common.contracts.images import Band
from pact.common.contracts.units import Meters

LONGEST_PLUME = 120_000.0
WIDENING = 0.5
LEVELS = 5
OVER_HILLS = 0.5
LOOKS = 64
SAMPLES = ((-math.sqrt(3), 1 / 6), (0.0, 2 / 3), (math.sqrt(3), 1 / 6))
ALL_KINDS = np.ones(len(Particles), dtype=np.float32)

type Values = NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SimulatedPlume:
    """A plume and what it comes from.

    Attributes:
        truth: What judges may know about it. Its source gives the place of the outlet.
        source: Of its puffs. The height of its outlet has to be that of `truth`.
    """

    truth: TruePlume
    source: PuffSource


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _ViewedPlume:
    """One plume at the moment of a view.

    `top` is the height of its highest puff. `image` holds its puffs as the camera sees them: the
    depth of each kind of particles, and then the sum of depths times height. `shadow` holds the
    depths on a plane across the sunlight. `blurs` are the covariances that the same puffs have
    there in scattered light, which spreads on its way to the ground.
    """

    name: str
    top: Meters
    image: Blots
    shadow: Blots
    blurs: Values


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Air:
    """What plumes add to the light of one view.

    `dark` gives the depth of plumes between the Sun and the plane of shadows, and `glow` the share
    of sunlight in each narrow band that arrives there scattered.

    `levels` gives, for row, column and height, three values for each narrow band: the light of the
    air above that height, and how bright a white surface there looks in sunlight and in the light
    of the sky. `shadows` gives where the sunlight through that place crosses the plane of shadows.
    """

    view: TrueView
    plumes: tuple[_ViewedPlume, ...]
    dark: Blots
    glow: Blots
    veils: Veils
    levels: Smooth
    shadows: Smooth


def _by_height(nodes: Values, levels: Values, values: Values) -> Smooth:
    """Draw polynomials through values at nodes of the image, height after height."""
    places = [np.append(node, level) for level in levels for node in nodes.T]
    return smoothed(
        np.array(places, dtype=np.float64), values.reshape(len(places), values.size // len(places))
    )


def _blocks(shape: tuple[int, ...]) -> list[tuple[slice, ...]]:
    """Cut an array of pixels into blocks that reach as few plumes as possible."""
    side = int(PIXELS_AT_ONCE ** (1 / max(len(shape), 1)))
    return [
        tuple(slice(start, start + side) for start in corner)
        for corner in product(*(range(0, size, side) for size in shape))
    ]


def _ground_below(terrain: Terrain, north: Values, east: Values) -> Values:
    """Read the height of the ground at some places. Beyond the terrain, its edge goes on."""
    rows, columns = terrain.heights.shape
    middle = float(terrain.west) + float(terrain.column_spacing) * (columns - 1) / 2
    eastwards = (east - middle + 180) % 360 - 180 + middle - float(terrain.west)
    return heights_on(
        terrain,
        np.clip((north - float(terrain.south)) / float(terrain.row_spacing), 0, rows - 1),
        np.clip(eastwards / float(terrain.column_spacing), 0, columns - 1),
    )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Placed:
    """Puffs on the turning Earth: their centers and shapes along its axes (ITRF), and the rest.

    `above` is how far each center is above the ground, and `seen` which share of it no hill hides.
    `up` points up at the outlet.
    """

    up: Values
    places: Values
    shapes: Values
    areas: Values
    heights: Values
    above: Values
    seen: Values


def _seen(terrain: Terrain, spots: Values, ways: Values, tall: Values) -> Values:
    """Find which share of each puff no hill hides from the station.

    `spots` has latitude, longitude and height of each puff. `ways` tells how many degrees north and
    east a line of sight passes for each meter that it is higher.
    """
    room = np.maximum(float(terrain.heights.max()) - spots[:, 2], 0)
    higher = room * np.linspace(1 / LOOKS, 1, LOOKS)[:, None]
    ground = _ground_below(
        terrain, spots[:, 0] + higher * ways[:, 0], spots[:, 1] + higher * ways[:, 1]
    )
    clearance = np.min(spots[:, 2] + higher - ground, axis=0)
    return np.clip(1 + clearance / tall, 0, 1)


def _placed(puffs: Puffs, plume: SimulatedPlume, view: TrueView, terrain: Terrain) -> _Placed:
    """Put puffs on the Earth, over its hills, and find which of them the station sees."""
    below = [np.array(float(one)) for one in geodetic(plume.truth.source)]
    shrink = METERS_PER_DEGREE * np.cos(np.radians(below[0]))
    north = below[0] + puffs.centers[:, 1] / METERS_PER_DEGREE
    east = below[1] + puffs.centers[:, 0] / shrink
    floor = _ground_below(terrain, below[0], below[1])
    ground = _ground_below(terrain, north, east)
    lifted = np.maximum(
        puffs.centers[:, 2], ground + OVER_HILLS * np.maximum(puffs.centers[:, 2] - floor, 0)
    )
    places, axes = earth_places(north, east, lifted), compass(below[0], below[1])
    station = view.experiment.station.position
    eye = np.array([float(station.x), float(station.y), float(station.z)])
    sights = (eye - places) @ axes.T
    ways = np.column_stack([sights[:, 1] / METERS_PER_DEGREE, sights[:, 0] / shrink])
    return _Placed(
        up=axes[2],
        places=places,
        shapes=axes.T @ puffs.shapes @ axes,
        areas=puffs.areas,
        heights=lifted,
        above=lifted - ground,
        seen=_seen(
            terrain,
            np.column_stack([north, east, lifted]),
            ways / sights[:, 2:],
            np.sqrt(puffs.shapes[:, 2, 2]),
        ),
    )


def _is_near(plume: SimulatedPlume, view: TrueView) -> bool:
    """Tell whether any part of a plume can be in view, however the wind blows."""
    source, station = plume.truth.source, view.experiment.station.position
    place = np.array([float(source.x), float(source.y), float(source.z)])
    sight = np.array([float(station.x), float(station.y), float(station.z)]) - place
    if float(np.dot(sight, place)) <= 0:
        return False
    pixels, changes = pixels_of(view, place[None])
    size = np.array([view.optics.height, view.optics.width])
    beyond = np.maximum(np.maximum(-pixels[0], pixels[0] - size), 0)
    return bool((beyond <= LONGEST_PLUME * np.linalg.norm(changes[0], axis=1)).all())


def _viewed(
    placed: _Placed, name: str, view: TrueView, frame: tuple[Values, Values]
) -> _ViewedPlume:
    """Look at puffs from the station, and from the Sun at the plane of shadows.

    `frame` is the origin of that plane and, as columns, its two axes.
    """
    sun = sun_at(view.experiment.station.valid_at).direction
    high = float(placed.up @ sun)
    pixels, changes = pixels_of(view, placed.places)
    sizes = np.linalg.norm(np.cross(changes[:, 0], changes[:, 1]), axis=1)
    depths = placed.areas * (placed.seen * sizes)[:, None]
    origin, across = frame
    spots = (placed.places - origin) @ across
    shapes = across.T @ placed.shapes @ across
    far = placed.above / max(high, math.cos(math.radians(LOWEST)))
    return _ViewedPlume(
        name=name,
        top=Meters(float(placed.heights.max(initial=0))),
        image=Blots(
            centers=pixels,
            shapes=changes @ placed.shapes @ changes.swapaxes(1, 2),
            amounts=np.column_stack([depths, depths.sum(axis=1) * placed.heights]),
        ),
        shadow=Blots(centers=spots, shapes=shapes, amounts=placed.areas),
        blurs=shapes + (WIDENING * far)[:, None, None] ** 2 * np.eye(2),
    )


def _frame(view: TrueView) -> tuple[Values, Values]:
    """Lay a plane across the sunlight, through the place below the station."""
    station = view.experiment.station
    below = geodetic(station.position)
    sun = sun_at(station.valid_at).direction
    first = np.cross(sun, np.eye(3)[np.argmin(np.abs(sun))])
    first /= np.linalg.norm(first)
    north, east = (np.array([float(one)]) for one in below)
    origin = earth_places(north, east, np.zeros(1))[0]
    return origin, np.column_stack([first, np.cross(sun, first)])


def _glow(plumes: tuple[_ViewedPlume, ...], dark: Blots, veils: Veils) -> Blots:
    """Spread the light that plumes scatter towards the ground.

    Each puff scatters as much as its share of all that the sunlight crosses there. So the shadow of
    a dense plume does not glow more than it takes away. A puff is denser in its middle than at its
    edge, so the share is the mean over nine places in it.
    """
    pixels = np.concatenate([plume.image.centers for plume in plumes])
    sides = np.linalg.cholesky(dark.shapes)
    shares = np.zeros((len(pixels), veils.shades.shape[1]))
    for (first, weight), (second, other) in product(SAMPLES, SAMPLES):
        depths = heights_of(dark, dark.centers + sides @ np.array([first, second]))
        total = np.maximum(depths @ ALL_KINDS, np.finfo(np.float32).tiny)
        shares += weight * other * veils.read(veils.shades, pixels, depths) / total[:, None]
    amounts = dark.amounts.sum(axis=1)[:, None] * shares
    shapes = np.concatenate([plume.blurs for plume in plumes])
    return Blots(centers=dark.centers, shapes=shapes, amounts=amounts)


class PlumedEarth(Scene):
    """Ground, air, Sun and plumes, without clouds.

    A plume that lies over a hill casts its shadow as if the hill were not in the way, even on a
    slope that it does not shade because it lies lower: this happens only where the ground is
    steeper than the Sun is high. Plumes do not darken the light of the sky, and they do not light
    the ground between them.
    """

    def __init__(
        self,
        earth: ClearEarth,
        plumes: Sequence[SimulatedPlume],
        unseen: frozenset[str] = frozenset(),
    ) -> None:
        """Put plumes over the ground.

        Args:
            earth: The same scene without them.
            plumes: All there are, each with a name of its own.
            unseen: Names of those that only cast shadows.
        """
        self._earth = earth
        self._plumes = tuple(plumes)
        self._unseen = unseen
        self._views: dict[Optics, tuple[TrueView, tuple[_ViewedPlume, ...]]] = {}
        self._airs: dict[Band, _Air] = {}

    def _over(self, view: TrueView) -> tuple[_ViewedPlume, ...]:
        """Find every plume that may be in view, or remember them from the last time."""
        known = self._views.get(view.optics)
        if known is not None and known[0] == view:
            return known[1]
        frame, moment = _frame(view), view.experiment.station.valid_at
        terrain = self._earth.terrain
        viewed = tuple(
            _viewed(
                _placed(puffs_at(plume.source, moment), plume, view, terrain),
                plume.truth.name,
                view,
                frame,
            )
            for plume in self._plumes
            if _is_near(plume, view)
        )
        self._views[view.optics] = view, viewed
        return viewed

    def _air(self, lighting: Lighting, band: Band) -> _Air | None:
        """Work out the light around the plumes in view, or remember it. None are in most views."""
        view = lighting.view
        known = self._airs.get(band)
        if known is not None and known.view == view:
            return known
        viewed = tuple(plume for plume in self._over(view) if len(plume.image.centers))
        if not viewed:
            return None
        nodes, tops = nodes_of(view).astype(np.float64), float(max(plume.top for plume in viewed))
        low = max(float(self._earth.terrain.heights.min()), 0)
        levels = np.linspace(low, max(tops, low + LEVEL_STEP), LEVELS)
        steps = np.arange(lighting.by_level.shape[1]) * LEVEL_STEP
        white = blended(np.moveaxis(lighting.by_level, 1, -1), (steps,), (levels,))
        origin, across = _frame(view)
        rows, columns = nodes
        places = [places_at(view, rows, columns, Meters(level)) for level in levels]
        veils = veils_over(band, lighting.angles, np.unique(rows), np.unique(columns))
        dark = together([plume.shadow for plume in viewed])
        found = _Air(
            view=view,
            plumes=viewed,
            dark=dark,
            glow=_glow(viewed, dark, veils),
            veils=veils,
            levels=_by_height(nodes, levels, np.transpose(white, (3, 1, 0, 2))),
            shadows=_by_height(nodes, levels, (np.array(places) - origin) @ across),
        )
        self._airs[band] = found
        return found

    def _through(self, air: _Air, parts: EarthLight) -> NDArray[np.float32]:
        """Put the plumes between the camera and some pixels, and between these and the Sun."""
        pixels, veils = parts.places[:, :2].astype(np.float64), air.veils
        spots = air.shadows.at(parts.places).astype(np.float64)
        sunny, waves = parts.sunny, parts.waves
        dark, glow = heights_of(air.dark, spots), heights_of(air.glow, spots)
        some = np.flatnonzero((dark @ ALL_KINDS > 0) | (glow[:, 0] > 0))
        straight = veils.straight(dark[some])
        sunny[some] *= straight + glow[some]
        waves[some] *= straight
        light = parts.paths + sunny + parts.others + waves
        each = {plume.name: heights_of(plume.image, pixels) for plume in air.plumes}
        some = np.flatnonzero(sum(depths[:, :-1] @ ALL_KINDS for depths in each.values()))
        seen = np.zeros((len(some), len(Particles) + 1), dtype=np.float32)
        for name, depths in each.items():
            if name not in self._unseen:
                seen += depths[some]
        depths, total = seen[:, :-1], seen[:, :-1] @ ALL_KINDS
        heights = np.divide(seen[:, -1], total, out=np.zeros_like(total), where=total > 0)
        above = air.levels.at(np.column_stack([parts.places[some, :2], heights]))
        path, sunlit, skylit = np.moveaxis(above.reshape(len(some), 3, light.shape[1]), 1, 0)
        reflections, returns, glows = (
            veils.read(table, pixels[some], depths)
            for table in (veils.reflections, veils.returns, veils.glows)
        )
        added = path + sunlit * reflections + skylit * returns + glows * parts.nearby[some]
        veiled = added + (light[some] - path) * veils.straight(depths)
        light[some] = np.where(total[:, None] > 0, veiled, light[some])
        return light

    @override
    def light(self, view: TrueView, band: Band, rows: ImagePlaces, columns: ImagePlaces) -> Light:
        lighting = self._earth.lighting(view, band)
        air = self._air(lighting, band)
        if air is None:
            return self._earth.light(view, band, rows, columns)
        found = np.empty((*rows.shape, len(NARROW_BANDS[band])), dtype=np.float32)
        for block in _blocks(rows.shape):
            some = rows[block].ravel(), columns[block].ravel()
            light = self._through(air, self._earth.parts(lighting, band, some[0], some[1]))
            found[block] = np.maximum(light, 0).reshape(found[block].shape)
        return found

    @override
    def truth(
        self, view: TrueView, band: Band, rows: ImagePlaces, columns: ImagePlaces
    ) -> tuple[PlumeTruth, ...]:
        pixels = np.column_stack([rows.ravel(), columns.ravel()]).astype(np.float64)
        bands = NARROW_BANDS[band]
        middle = len(bands) // 2 + (0 if band is Band.VISIBLE else len(NARROW_BANDS[Band.VISIBLE]))
        counts = [layer_tables()[kind].strengths[middle] for kind in Particles]
        plumes = {plume.truth.name: plume.truth for plume in self._plumes}
        found = []
        for plume in self._over(view):
            depth = heights_of(plume.image, pixels)[:, :-1] @ np.array(counts, dtype=np.float32)
            if plume.name not in self._unseen and depth.any():
                depth = depth.reshape(rows.shape)
                found.append(
                    PlumeTruth(
                        plume=plumes[plume.name], depth=depth, cloud_depth=np.zeros_like(depth)
                    )
                )
        return tuple(found)

    @override
    def without(self, plume: str) -> Scene:
        if plume not in {one.truth.name for one in self._plumes}:
            raise KeyError(plume)
        other = PlumedEarth(self._earth, self._plumes, self._unseen | {plume})
        other._views, other._airs = self._views, self._airs
        return other
