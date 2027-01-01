"""The simulated Earth under a clear sky: real ground in the light of the real Sun (SIM-004)."""

from dataclasses import dataclass
from itertools import product
from typing import Any, override

import numpy as np
from numpy.typing import NDArray

from pact.bench.world.air import (
    LEVEL_STEP,
    AirCondition,
    SkyAngles,
    Sun,
    air_above,
    air_tables,
    sun_at,
)
from pact.bench.world.ground import WHITE, Ground, glare, glitter, narrow_shares
from pact.bench.world.scene import ImagePlaces, Light, PlumeTruth, Scene, TrueView
from pact.bench.world.sightlines import (
    GroundPlaces,
    TracedView,
    compass,
    earth_places,
    ground_at,
    trace,
)
from pact.bench.world.terrain import METERS_PER_DEGREE, Terrain, between_points
from pact.common.contracts.images import Band
from pact.common.contracts.units import MetersPerSecond

NODES = (5, 9)
DEGREE = 3
AROUND = 500.0
FACTORS = 6
PIXELS_AT_ONCE = 50_000

type Values = NDArray[np.float64]


@dataclass(frozen=True, slots=True, eq=False)
class _Lighting:
    """The light over one view, as polynomials of row, column and height.

    Within a view, the directions of Sun and station change so little that this is exact to 0.1% in
    color and 2% in the infrared, and much faster than looking up every pixel. `factors` has one row
    for each product of powers, and one column for each factor and narrow band, then for east, north
    and up of the Sun. `middle` and `reach` bring row, column and height to between -1 and 1.
    """

    view: TrueView
    traced: TracedView
    factors: NDArray[np.float32]
    middle: NDArray[np.float32]
    reach: NDArray[np.float32]


def _powers(places: NDArray[Any]) -> NDArray[Any]:
    """List the products of powers of row, column and height up to `DEGREE`, in the last axis."""
    powers = [np.ones_like(places)]
    for _ in range(DEGREE):
        powers.append(powers[-1] * places)
    return np.stack(
        [
            powers[row][:, 0] * powers[column][:, 1] * powers[height][:, 2]
            for row, column, height in product(range(DEGREE + 1), repeat=3)
            if row + column + height <= DEGREE
        ],
        axis=-1,
    )


def _surroundings(ground: Ground) -> tuple[NDArray[np.float32], tuple[int, int]]:
    """Average the ground over blocks of about `AROUND` meters, with a copy of the edge around."""
    shrink = np.cos(np.radians(float(ground.south)))
    sides = float(ground.row_spacing), float(ground.column_spacing) * shrink
    rows, columns = (
        min(max(1, round(AROUND / (side * METERS_PER_DEGREE))), size)
        for side, size in zip(sides, ground.shares.shape[:2], strict=True)
    )
    high, wide = ground.shares.shape[0] // rows, ground.shares.shape[1] // columns
    blocks = ground.shares[: high * rows, : wide * columns].reshape(high, rows, wide, columns, -1)
    means = blocks.mean(axis=(1, 3), dtype=np.float32)
    return np.pad(means, ((1, 1), (1, 1), (0, 0)), mode="edge"), (rows, columns)


def _sky(view: TrueView, north: Values, east: Values, sun: Values) -> tuple[SkyAngles, Values]:
    """Find where the Sun and the station stand over some places, and the Sun on their compass."""
    ways = compass(north, east)
    towards: Values = ways @ sun
    station = view.experiment.station.position
    eye = np.array([float(station.x), float(station.y), float(station.z)])
    line = eye - earth_places(north, east, np.zeros_like(north))
    seen = np.einsum("nij,nj->ni", ways, line / np.linalg.norm(line, axis=1, keepdims=True))
    bearing = np.arctan2(towards[:, 0], towards[:, 1]) - np.arctan2(-seen[:, 0], -seen[:, 1])
    angles = SkyAngles(
        zeniths=np.degrees(np.arccos(np.clip(towards[:, 2], -1, 1))),
        views=np.degrees(np.arccos(np.clip(seen[:, 2], -1, 1))),
        azimuths=np.degrees(np.arccos(np.cos(bearing))),
    )
    return angles, towards


def _fitted(places: Values, values: Values) -> tuple[NDArray[np.float32], ...]:
    """Draw polynomials through values, one in each column, that are known at some places."""
    middle = (places.max(axis=0) + places.min(axis=0)) / 2
    reach = np.ptp(places, axis=0) / 2
    factors = np.linalg.lstsq(_powers((places - middle) / reach), values)[0]
    return tuple(one.astype(np.float32) for one in (factors, middle, reach))


class ClearEarth(Scene):
    """Ground, air and Sun, without plumes and clouds.

    Hills hide what lies behind them from the cameras, and slopes that face away from the Sun are
    dark. But a hill casts no shadow on other land. Below the ellipsoid, the air is that at it.
    """

    def __init__(
        self, terrain: Terrain, ground: Ground, condition: AirCondition, wind: MetersPerSecond
    ) -> None:
        """Lay out the ground.

        Args:
            terrain: Its heights.
            ground: What it reflects. It has to reach as far as the cameras look.
            condition: How clear the air is.
            wind: How fast it blows. Only water shows it.
        """
        self._terrain = terrain
        self._ground = ground
        self._condition = condition
        self._wind = wind
        shrink = np.cos(np.radians(float(terrain.south)))
        spacings = [float(one) * METERS_PER_DEGREE for one in terrain.spacings]
        rises = np.gradient(terrain.heights, spacings[0], spacings[1] * shrink)
        self._slopes = np.stack(rises, axis=-1).astype(np.float32)
        self._around, self._block = _surroundings(ground)
        self._lightings: dict[Band, _Lighting] = {}

    def _factors(self, band: Band, angles: SkyAngles, sun: Sun, up: Values) -> Values:
        """Compute what `light` multiplies with the ground. Axes: factor, level, place, band."""
        air = air_above(air_tables(), band, self._condition, angles)
        light = air.directs * sun.brightness
        rising = np.maximum(up, 0)
        return np.stack(
            [
                air.paths * sun.brightness,
                light
                * narrow_shares(glare(angles, self._ground.zenith).astype(np.float32), band).T,
                light * air.skies,
                light * air.blurs * (rising + air.skies),
                light * rising * glitter(angles, self._wind),
                np.broadcast_to(air.returns, light.shape),
            ]
        ).swapaxes(2, 3)

    def _lighting(self, view: TrueView, band: Band) -> _Lighting:
        """Work out the light over a view, or remember it from the last time."""
        known = self._lightings.get(band)
        if known is not None and known.view == view:
            return known
        size = view.optics.height, view.optics.width
        sides = [
            np.linspace(0, n - 1, k, dtype=np.float32) for n, k in zip(size, NODES, strict=True)
        ]
        nodes = np.stack([one.ravel() for one in np.meshgrid(*sides, indexing="ij")])
        traced = trace(view, self._terrain)
        places = ground_at(traced, *nodes)
        sun = sun_at(view.experiment.station.valid_at)
        north = float(self._terrain.south) + places.north.astype(np.float64)
        east = float(self._terrain.west) + places.east.astype(np.float64)
        angles, towards = _sky(view, north, east, sun.direction)
        seen = traced.hits[2] // LEVEL_STEP
        low = max(0, int(seen.min()))
        high = max(int(seen.max()) + 1, low + DEGREE)
        factors = self._factors(band, angles, sun, towards[:, 2])[:, low : high + 1]
        levels = np.repeat(np.arange(low, high + 1) * LEVEL_STEP, nodes.shape[1])
        repeated = np.tile(nodes, high + 1 - low)
        values = np.moveaxis(factors, 0, 2).reshape(len(levels), -1)
        fitted = _fitted(
            np.stack([*repeated, levels], axis=-1).astype(np.float64),
            np.hstack([values, np.tile(towards, (high + 1 - low, 1))]),
        )
        found = _Lighting(view, traced, *fitted)
        self._lightings[band] = found
        return found

    def _reflected(
        self, places: GroundPlaces, band: Band
    ) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        """Read what the ground reflects, what the land around it does, and the share of water."""
        ground = self._ground
        rows = places.north.ravel() + float(self._terrain.south - ground.south)
        columns = places.east.ravel() + float(self._terrain.west - ground.west)
        rows, columns = rows / float(ground.row_spacing), columns / float(ground.column_spacing)
        shares = between_points(ground.shares, rows, columns) / np.float32(WHITE)
        inside = [
            np.clip((along + 0.5) / block + 0.5, 0, size - 1, dtype=np.float32)
            for along, block, size in zip(
                (rows, columns), self._block, self._around.shape[:2], strict=True
            )
        ]
        nearby = between_points(self._around, *inside)
        return (
            narrow_shares(shares, band),
            narrow_shares(nearby / np.float32(WHITE), band),
            shares[:, -1:],
        )

    def _strip(
        self, lighting: _Lighting, band: Band, rows: ImagePlaces, columns: ImagePlaces
    ) -> Light:
        """Compute the light of so few pixels that the numbers stay in the processor's cache."""
        places = ground_at(lighting.traced, rows, columns)
        at = np.stack([rows, columns, np.maximum(places.heights, 0)], axis=-1).reshape(-1, 3)
        known = _powers((at - lighting.middle) / lighting.reach) @ lighting.factors
        east, north, up = known[:, -3:].T
        path, sunlit, skylit, around, waves, back = np.moveaxis(
            known[:, :-3].reshape(len(known), FACTORS, -1), 1, 0
        )
        slopes = between_points(
            self._slopes,
            places.north.ravel() / float(self._terrain.row_spacing),
            places.east.ravel() / float(self._terrain.column_spacing),
        )
        facing = np.maximum(up - slopes[:, 0] * north - slopes[:, 1] * east, 0)
        facing /= np.sqrt(1 + np.sum(slopes**2, axis=1))
        here, there, water = self._reflected(places, band)
        surface = here * (sunlit * facing[:, None] + skylit) + there * around
        light = path + surface / (1 - back * there) + water * waves
        return np.maximum(light, 0).astype(np.float32).reshape(*rows.shape, -1)

    @override
    def light(self, view: TrueView, band: Band, rows: ImagePlaces, columns: ImagePlaces) -> Light:
        lighting = self._lighting(view, band)
        strips = rows.size // PIXELS_AT_ONCE + 1
        pieces = zip(np.array_split(rows, strips), np.array_split(columns, strips), strict=True)
        return np.concatenate([self._strip(lighting, band, *piece) for piece in pieces])

    @override
    def truth(
        self, view: TrueView, band: Band, rows: ImagePlaces, columns: ImagePlaces
    ) -> tuple[PlumeTruth, ...]:
        return ()

    @override
    def without(self, plume: str) -> Scene:
        raise KeyError(plume)
