"""The simulated Earth under a clear sky: real ground in the light of the real Sun (SIM-004)."""

from dataclasses import dataclass
from typing import override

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
from pact.bench.world.ground import (
    WHITE,
    Ground,
    glare,
    glitter,
    narrow_shares,
    surroundings,
)
from pact.bench.world.scene import ImagePlaces, Light, PlumeTruth, Scene, TrueView
from pact.bench.world.sightlines import (
    GroundPlaces,
    TracedView,
    compass,
    earth_places,
    ground_at,
    trace,
)
from pact.bench.world.smooth import Smooth, smoothed
from pact.bench.world.terrain import METERS_PER_DEGREE, Terrain, between_points
from pact.common.contracts.images import Band
from pact.common.contracts.units import MetersPerSecond

NODES = (5j, 9j)
LEAST_LEVELS = 4
FACTORS = 7
FAINTEST = 1e-300
PIXELS_AT_ONCE = 50_000

type Values = NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Lighting:
    """The light over one view.

    Within a view, the directions of Sun and station change so little that polynomials are exact to
    0.5%, and much faster than looking up every pixel. `factors` gives `FACTORS` values for each
    narrow band, and then east, north and up of the Sun. Of the glitter of waves it gives
    the logarithm, because that fades by many powers of ten within one view.
    """

    view: TrueView
    traced: TracedView
    factors: Smooth


def _shares_at(ground: Ground, terrain: Terrain, places: GroundPlaces) -> NDArray[np.float32]:
    """Read what the ground reflects, as shares of 1. Places count from the corner of `terrain`."""
    north = places.north.ravel() + float(terrain.south - ground.south)
    away = float(terrain.west - ground.west)
    middle = float(ground.column_spacing) * (ground.shares.shape[1] - 1) / 2
    turns = round((float(places.east.mean()) + away - middle) / 360)
    east = places.east.ravel() + (away - 360 * turns)
    found = between_points(
        ground.shares, north / float(ground.row_spacing), east / float(ground.column_spacing)
    )
    return found / np.float32(WHITE)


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
        self._surroundings = surroundings(ground)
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
                light * rising,
                np.log(np.maximum(glitter(angles, self._wind), FAINTEST)) * np.ones_like(light),
                np.broadcast_to(air.returns, light.shape),
            ]
        ).swapaxes(2, 3)

    def _lighting(self, view: TrueView, band: Band) -> _Lighting:
        """Work out the light over a view, or remember it from the last time."""
        known = self._lightings.get(band)
        if known is not None and known.view == view:
            return known
        nodes = np.mgrid[: view.optics.height : NODES[0], : view.optics.width : NODES[1]]
        nodes = nodes.reshape(2, -1).astype(np.float32)
        traced = trace(view, self._terrain)
        places = ground_at(traced, *nodes)
        sun = sun_at(view.experiment.station.valid_at)
        north = float(self._terrain.south) + places.north.astype(np.float64)
        east = float(self._terrain.west) + places.east.astype(np.float64)
        angles, towards = _sky(view, north, east, sun.direction)
        seen = np.maximum(traced.hits[2], 0) // LEVEL_STEP
        levels = np.arange(int(seen.min()), int(seen.max()) + LEAST_LEVELS)
        factors = self._factors(band, angles, sun, towards[:, 2])[:, levels]
        known_at = [np.append(node, level) for level in levels * LEVEL_STEP for node in nodes.T]
        values = [
            np.append(factors[:, level, node], towards[node])
            for level in range(len(levels))
            for node in range(nodes.shape[1])
        ]
        smooth = smoothed(np.array(known_at, dtype=np.float64), np.array(values))
        found = _Lighting(view=view, traced=traced, factors=smooth)
        self._lightings[band] = found
        return found

    def _strip(
        self, lighting: _Lighting, band: Band, rows: ImagePlaces, columns: ImagePlaces
    ) -> Light:
        """Compute the light of so few pixels that the numbers stay in the processor's cache."""
        places = ground_at(lighting.traced, rows, columns)
        at = np.stack([rows, columns, np.maximum(places.heights, 0)], axis=-1).reshape(-1, 3)
        known = lighting.factors.at(at)
        east, north, up = known[:, -3:].T
        path, sunlit, skylit, around, level, waves, back = np.moveaxis(
            known[:, :-3].reshape(len(known), FACTORS, -1), 1, 0
        )
        slopes = between_points(
            self._slopes,
            places.north.ravel() / float(self._terrain.row_spacing),
            places.east.ravel() / float(self._terrain.column_spacing),
        )
        facing = np.maximum(up - slopes[:, 0] * north - slopes[:, 1] * east, 0)
        facing /= np.sqrt(1 + np.sum(slopes**2, axis=1))
        shares = _shares_at(self._ground, self._terrain, places)
        nearby = _shares_at(self._surroundings, self._terrain, places)
        here, there = narrow_shares(shares, band), narrow_shares(nearby, band)
        surface = here * (sunlit * facing[:, None] + skylit) + there * around
        light = path + surface / (1 - back * there) + shares[:, -1:] * level * np.exp(waves)
        return np.maximum(light, 0).astype(np.float32)

    @override
    def light(self, view: TrueView, band: Band, rows: ImagePlaces, columns: ImagePlaces) -> Light:
        lighting = self._lighting(view, band)
        flat = rows.ravel(), columns.ravel()
        strips = [
            self._strip(lighting, band, *(one[start : start + PIXELS_AT_ONCE] for one in flat))
            for start in range(0, rows.size, PIXELS_AT_ONCE)
        ]
        return np.concatenate(strips).reshape(*rows.shape, -1)

    @override
    def truth(
        self, view: TrueView, band: Band, rows: ImagePlaces, columns: ImagePlaces
    ) -> tuple[PlumeTruth, ...]:
        return ()

    @override
    def without(self, plume: str) -> Scene:
        raise KeyError(plume)
