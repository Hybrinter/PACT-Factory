"""What a layer of droplets, smoke or dust does to light, such as a plume or a cloud (SIM-004).

Tables made by `pact-scenery layers` hold the light that is scattered more than once. What is
scattered once follows from a formula, because rainbows and glories are too narrow for a table.
Together they are within 3% of the full computation in 95% of cases. With the Sun at least 20
degrees up and the station at most 60 degrees from straight up, they are within 5% in all tried.
Beyond that, very thin layers can be 12% off.

Light that droplets hardly turn aside counts as not scattered: behind them, one still sees the
ground. Every depth is the optical depth straight down at 550 nm.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from functools import cache
from importlib import resources

import numpy as np
from numpy.typing import NDArray

from pact.bench.world.air import NARROW_BANDS, SkyAngles
from pact.bench.world.smooth import blended, curved
from pact.common.contracts.images import Band

HEAD_OF_LAYERS = 6
HEAD_OF_SPHERES = 3
FAINTEST = 1e-12
LOWEST = 85.0

type Values = NDArray[np.float64]


class Particles(StrEnum):
    """What floats in a layer."""

    DROPLETS = "droplets"
    SMOKE = "smoke"
    SOOT = "soot"
    DUST = "dust"


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LayerTable:
    """What layers of one kind of particles do. Every table begins with the axis of narrow bands.

    Attributes:
        depths: For which layers.
        zeniths: Of the Sun, in degrees.
        views: Of the station.
        azimuths: 0 if the camera looks towards the Sun.
        turns: By how many degrees light is turned aside, 0 to 180.
        strengths: How much of a depth counts in each band.
        once: What a particle scatters once, for each of `turns`.
        often: Light that is scattered more than once and then seen, as a share of what a white
            surface reflects. More axes: depth, zenith, view, azimuth.
        totals: The share of light that gets through. More axes: depth, zenith.
        returns: The share of light from below that is sent back. One more axis: depth.
    """

    depths: Values
    zeniths: Values
    views: Values
    azimuths: Values
    turns: Values
    strengths: Values
    once: Values
    often: Values
    totals: Values
    returns: Values


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class LayerLight:
    """What some layers do to light. Each has the axes layer and narrow band.

    Attributes:
        reflections: How bright they look in the sunlight, as a share of what a white surface in the
            same place would reflect.
        directs: The share of light that the station sees through them, unscattered.
        totals: The share of light from below that arrives, scattered light included.
        sun_directs: The share of sunlight that crosses them unscattered.
        sun_totals: The same, scattered light included. The rest is their shadow.
        returns: The share of light from every side that they send back.
    """

    reflections: Values
    directs: Values
    totals: Values
    sun_directs: Values
    sun_totals: Values
    returns: Values


def read_layers(layers: str, spheres: str) -> Mapping[Particles, LayerTable]:
    """Read what `pact-scenery layers` wrote.

    Args:
        layers: The contents of `layers.csv`.
        spheres: The contents of `spheres.csv`.

    Returns:
        One table for each kind of particles in them.

    Raises:
        ValueError: If a row is missing or damaged.
    """
    (head, *rows), (turns, *kinds) = (
        [line.split(",") for line in text.splitlines()] for text in (layers, spheres)
    )
    angles = np.array([name.split("/") for name in head[HEAD_OF_LAYERS:]], dtype=np.float64)
    views, azimuths = np.unique(angles[:, 0]), np.unique(angles[:, 1])
    tables = {}
    for particles in map(Particles, dict.fromkeys(row[0] for row in kinds)):
        cases = np.array([row[1:] for row in rows if row[0] == particles], dtype=np.float64)
        one = np.array([row[1:] for row in kinds if row[0] == particles], dtype=np.float64)
        depths, zeniths = np.unique(cases[:, 1]), np.unique(cases[:, 2])
        cases = cases.reshape(len(one), len(depths), len(zeniths), -1)
        tables[particles] = LayerTable(
            depths=depths,
            zeniths=zeniths,
            views=views,
            azimuths=azimuths,
            turns=np.array(turns[HEAD_OF_SPHERES:], dtype=np.float64),
            strengths=one[:, HEAD_OF_SPHERES - 2],
            once=one[:, HEAD_OF_SPHERES - 1 :],
            often=cases[..., HEAD_OF_LAYERS - 1 :].reshape(
                *cases.shape[:3], len(views), len(azimuths)
            ),
            totals=cases[..., 3],
            returns=cases[..., 4].mean(axis=2),
        )
    return tables


@cache
def layer_tables() -> Mapping[Particles, LayerTable]:
    """Load the tables that come with the simulator.

    Returns:
        Those of `records/`, read once.
    """
    records = resources.files("pact.bench.world") / "records"
    layers, spheres = (
        (records / name).read_bytes().decode() for name in ("layers.csv", "spheres.csv")
    )
    return read_layers(layers, spheres)


def scattered_once(
    turns: Values, once: Values, strengths: Values, angles: SkyAngles, depths: Values
) -> Values:
    """Compute the light that layers scatter a single time towards the station.

    Args:
        turns: By how many degrees light is turned aside, rising.
        once: A quarter of what one particle scatters for each of them. Axes: band, turn.
        strengths: How much of a depth counts in each band.
        angles: Where Sun and station stand, for each layer.
        depths: How thick each of them is.

    Returns:
        Shares of what a white surface in the same place would reflect. Axes: band, layer.
    """
    sun, eye = (
        np.cos(np.radians(np.minimum(one, LOWEST))) for one in (angles.zeniths, angles.views)
    )
    across = np.sqrt((1 - sun**2) * (1 - eye**2)) * np.cos(np.radians(angles.azimuths))
    turned = np.degrees(np.arccos(np.clip(across - sun * eye, -1, 1)))
    dimmed = -np.expm1(-strengths[:, None] * depths * (1 / sun + 1 / eye))
    share: Values = blended(once, (turns,), (turned,)) / (sun + eye) * dimmed
    return share


def layer_light(table: LayerTable, band: Band, angles: SkyAngles, depths: Values) -> LayerLight:
    """Work out what layers do to light, each from its own direction.

    Args:
        table: For their kind of particles.
        band: The camera in question, which decides the narrow bands.
        angles: Where Sun and station stand, for each layer. Lower than 5 degrees above the horizon,
            or below it, they count as if they were 5 degrees up.
        depths: How thick each of them is. None does nothing. One beyond the last depth of the table
            counts as that one.

    Returns:
        Shares for each layer and narrow band.
    """
    first = 0 if band is Band.VISIBLE else len(NARROW_BANDS[Band.VISIBLE])
    bands = slice(first, first + len(NARROW_BANDS[band]))
    lowest, highest = table.depths[0], table.depths[-1]
    some = np.minimum(depths, highest)
    places, nodes = np.log(np.maximum(some, lowest)), np.log(table.depths)
    thinner = np.minimum(some / lowest, 1)

    def through(slants: Values) -> tuple[Values, Values]:
        losses = -np.log(np.minimum(table.totals[bands], 1 - FAINTEST))
        known = blended(np.log(losses), (table.zeniths,), (slants,))
        total = np.exp(-np.exp(curved(known, nodes, places)) * thinner)
        cosine = np.cos(np.radians(np.minimum(slants, LOWEST)))
        return np.exp(-table.strengths[bands, None] * some / cosine).T, total.T

    often = blended(
        np.log(np.maximum(table.often[bands], FAINTEST)),
        (table.zeniths, table.views, table.azimuths),
        (angles.zeniths, angles.views, angles.azimuths),
    )
    once = scattered_once(table.turns, table.once[bands], table.strengths[bands], angles, some)
    backs = np.broadcast_to(
        table.returns[bands][..., None], (*table.returns[bands].shape, len(some))
    )
    returns = np.exp(curved(np.log(backs), nodes, places)) * thinner
    (directs, totals), (sun_directs, sun_totals) = through(angles.views), through(angles.zeniths)
    return LayerLight(
        reflections=(np.exp(curved(often, nodes, places)) * thinner**2 + once).T,
        directs=directs,
        totals=totals,
        sun_directs=sun_directs,
        sun_totals=sun_totals,
        returns=returns.T,
    )
