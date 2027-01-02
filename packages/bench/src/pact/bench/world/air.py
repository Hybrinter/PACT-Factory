"""The Sun, and what clear or hazy air does to its light (SIM-004).

Tables made by `pact-scenery air` say how air scatters light, for one surface at a time: how much
the air above it sends to space, and how much light gets through. Light loses the same share on the
way down as on the way up at the same angle, so one table serves both. What gases swallow is a
factor of its own, with a table for each height, because the lines of a gas are narrower where the
pressure is low. Over ground up to 5.5 km and with the Sun 20 degrees up or more, direct light is
within 3% of a sum over every spectral line. Light that is scattered as well was within 4% in the
cases tried at sea level.

Light is given for narrow bands, in watts per square meter, steradian and micrometer.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from importlib import resources
from itertools import product

import numpy as np
import satkit
from numpy.typing import NDArray

from pact.bench.world.propagation import flight_settings
from pact.common.contracts.images import Band
from pact.common.contracts.units import Meters, Seconds, Unitless

NARROW_BANDS: Mapping[Band, tuple[tuple[Meters, Meters], ...]] = {
    Band.VISIBLE: (
        (Meters(420e-9), Meters(510e-9)),
        (Meters(510e-9), Meters(590e-9)),
        (Meters(590e-9), Meters(680e-9)),
    ),
    Band.SWIR: (
        (Meters(900e-9), Meters(980e-9)),
        (Meters(980e-9), Meters(1100e-9)),
        (Meters(1100e-9), Meters(1160e-9)),
        (Meters(1160e-9), Meters(1330e-9)),
        (Meters(1330e-9), Meters(1500e-9)),
        (Meters(1500e-9), Meters(1700e-9)),
    ),
}
LEVEL_STEP = 250.0
VAPOR_DEPTH = 2100.0
AIR_DEPTH = 8000.0
EARTH_RADIUS = 6_371_000.0
ASTRONOMICAL_UNIT = 149_597_870_700.0
ROW_HEAD = 8
THINNEST = 1e-9
DARKEST = 1e-30

type Values = NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class AirTables:
    """What `pact-scenery air` has computed. Angles are in degrees, counted from straight up.

    The first axis of every table is the narrow band, color bands first.

    Attributes:
        hazes: Optical depths of haze from sea level up, at 550 nm.
        heights: Of the surface below the air, in meters.
        zeniths: Of the Sun.
        views: Of the station.
        azimuths: Between looking at the Sun, 0, and having it in the back, 180.
        sunlight: What arrives outside the air at the mean distance of the Sun, in watts per square
            meter and micrometer.
        paths: Light that air over a black surface sends to space, as a share of what a white
            surface would send that faces the Sun in space. Axes: band, haze, height, zenith, view,
            azimuth.
        directs: The share of light that crosses the air without being scattered. Axes: band, haze,
            height, zenith.
        totals: The same, scattered light included.
        returns: The share of light from the surface that the air sends back down. Axes: band, haze,
            height.
        gases: The share that gases let through, by name of the gas. Axes: band, height, amount.
        amounts: For each gas, the amounts that its table is for: millimeters of water for `vapor`,
            and for `mixed` and `ozone` multiples of what lies straight above the sea.
    """

    hazes: Values
    heights: Values
    zeniths: Values
    views: Values
    azimuths: Values
    sunlight: Values
    paths: Values
    directs: Values
    totals: Values
    returns: Values
    gases: Mapping[str, Values]
    amounts: Mapping[str, Values]


@dataclass(frozen=True, slots=True, kw_only=True)
class AirCondition:
    """How clear the air is, the same over a whole view.

    Attributes:
        haze: Its optical depth from sea level up, at 550 nm. It thins out with height.
        vapor: How deep the water would be if all vapor above the sea rained out.
    """

    haze: Unitless
    vapor: Meters


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Sun:
    """Where the Sun stands at one moment.

    Attributes:
        direction: A vector of length 1 towards it, turning with the Earth (ITRF).
        brightness: Its light relative to that at the mean distance, between 0.96 and 1.04.
    """

    direction: Values
    brightness: Unitless


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class SkyAngles:
    """Where the Sun and the station stand, as seen from some places on the ground.

    Attributes:
        zeniths: How far the Sun is from straight up, in degrees. More than 90 at night.
        views: The same for the station.
        azimuths: 0 if the camera
            looks towards the Sun, 180 if it has it in the back.
    """

    zeniths: Values
    views: Values
    azimuths: Values


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class AirAbove:
    """What air does to the light of a surface, at every `LEVEL_STEP` of height from the sea up.

    A flat surface at one of these heights, which reflects the share r and lies in surroundings that
    reflect the same, looks as bright as
    `paths + directs * (1 + blurs) * r * (cos(zenith of the Sun) + skies) / (1 - returns * r)`.

    Attributes:
        paths: Light from the air between the surface and the station. Axes: level, narrow band,
            direction.
        directs: How bright a white surface that faces the Sun looks from the station, without the
            light of the sky. The same axes.
        blurs: Light that the air scatters on the way up, relative to what it lets through
            unscattered. It carries the color of the surroundings. The same axes.
        skies: Light of the sky on a flat surface, relative to that of the Sun on one that faces it.
            The same axes.
        returns: The share of light from the surface that the air sends back down. The same axes,
            but only one direction, as all are alike.
    """

    paths: Values
    directs: Values
    blurs: Values
    skies: Values
    returns: Values


def sun_at(moment: Seconds) -> Sun:
    """Compute where the Sun stands over the turning Earth, and how far away it is.

    Args:
        moment: In true UTC.

    Returns:
        Where it stands, and how bright it is at that distance.
    """
    flight_settings()
    at = satkit.time.from_unixtime(float(moment))
    place = satkit.frametransform.qgcrf2itrf(at) * satkit.sun.pos_gcrf(at)
    distance = float(np.linalg.norm(place))
    return Sun(
        direction=np.asarray(place) / distance,
        brightness=(ASTRONOMICAL_UNIT / distance) ** 2,
    )


def read_air(scattering: str, gases: str) -> AirTables:
    """Read what `pact-scenery air` wrote.

    Args:
        scattering: The contents of `air.csv`.
        gases: The contents of `gases.csv`.

    Returns:
        The tables, ready for `air_above`.

    Raises:
        ValueError: If a row is missing or damaged.
    """
    head, *lines = scattering.splitlines()
    rows = np.array([line.split(",") for line in lines], dtype=np.float64)
    bands, hazes, heights, zeniths = (np.unique(rows[:, column]) for column in range(4))
    shape = len(bands), len(hazes), len(heights), len(zeniths)
    full = len(bands), len(heights)
    angles = np.array([name.split("/") for name in head.split(",")[ROW_HEAD:]], dtype=np.float64)
    views, azimuths = np.unique(angles[:, 0]), np.unique(angles[:, 1])
    sunlight, directs, totals, returns = np.moveaxis(rows[:, 4:ROW_HEAD].reshape(*shape, 4), -1, 0)
    parts = [line.split(",") for line in gases.splitlines()[1:]]
    names = dict.fromkeys(name for _, name, *_ in parts)
    curves = {
        name: np.array([(at, share) for _, gas, _, at, share in parts if gas == name], np.float64)
        for name in names
    }
    return AirTables(
        hazes=hazes,
        heights=heights,
        zeniths=zeniths,
        views=views,
        azimuths=azimuths,
        sunlight=sunlight.mean(axis=(1, 2, 3)),
        paths=rows[:, ROW_HEAD:].reshape(*shape, len(views), len(azimuths)),
        directs=directs,
        totals=totals,
        returns=returns.mean(axis=-1),
        gases={name: curve[:, 1].reshape(*full, -1) for name, curve in curves.items()},
        amounts={name: np.unique(curve[:, 0]) for name, curve in curves.items()},
    )


@cache
def air_tables() -> AirTables:
    """Load the tables that come with the simulator.

    Returns:
        Those of `records/`, read once.
    """
    records = resources.files("pact.bench.world") / "records"
    scattering, gases = (
        (records / name).read_bytes().decode() for name in ("air.csv", "gases.csv")
    )
    return read_air(scattering, gases)


def _between(nodes: Values, wanted: Values) -> tuple[NDArray[np.int64], Values]:
    """Find the node below each wanted value, and how far it is to the next. The ends hold on."""
    first = np.clip(np.searchsorted(nodes, wanted, side="right") - 1, 0, len(nodes) - 2)
    share = (wanted - nodes[first]) / (nodes[first + 1] - nodes[first])
    return first, np.clip(share, 0, 1)


def _blended(table: Values, axes: tuple[Values, ...], wanted: tuple[Values, ...]) -> Values:
    """Read a table between its nodes. Its last axes are `axes`, and one for the points is left."""
    shape = np.broadcast_shapes(*map(np.shape, wanted))
    blended = np.zeros((*table.shape[: table.ndim - len(axes)], *shape))
    sides = [((1 - share, at), (share, at + 1)) for at, share in map(_between, axes, wanted)]
    for corner in product(*sides):
        weight = math.prod(share for share, _ in corner)
        blended += table[(..., *(at for _, at in corner))] * weight
    return blended


def _air_mass(zeniths: Values) -> Values:
    """Count how much air a slanted line crosses, as multiples of a vertical one."""
    sine = np.sin(np.radians(zeniths)) / (1 + AIR_DEPTH / EARTH_RADIUS)
    mass: Values = 1 / np.sqrt(1 - sine**2)
    return mass


def _through_gases(
    tables: AirTables, bands: slice, vapor: Meters, heights: Values, masses: Values
) -> Values:
    """Find the share that gases above some heights let through, by height, band and direction."""
    there = {
        "vapor": 1000 * float(vapor) * np.exp(-heights / VAPOR_DEPTH),
        "mixed": np.exp(-heights / AIR_DEPTH),
        "ozone": np.ones_like(heights),
    }
    through = np.ones((len(heights), bands.stop - bands.start, len(masses)))
    for name, amounts in there.items():
        crossed = amounts[:, None] * masses
        axes = tables.heights, np.sqrt(tables.amounts[name])
        depths = np.log(np.maximum(tables.gases[name][bands], DARKEST))
        known = _blended(depths, axes, (heights[:, None], np.sqrt(crossed)))
        through *= np.exp(np.moveaxis(known, 0, 1))
    return through


def air_above(
    tables: AirTables,
    band: Band,
    condition: AirCondition,
    angles: SkyAngles,
) -> AirAbove:
    """Work out what the air does to light, for some directions.

    Args:
        tables: Such as `air_tables()`.
        band: The camera in question, which decides the narrow bands.
        condition: Haze beyond the last table counts as that of the last one.
        angles: One of each for every direction. From a zenith of 85 degrees on, the light of the
            Sun falls evenly to none at 90. Stations beyond the last view count as the last.

    Returns:
        Factors for the mean distance of the Sun, and for each direction in turn.
    """
    first = 0 if band is Band.VISIBLE else len(NARROW_BANDS[Band.VISIBLE])
    bands = slice(first, first + len(NARROW_BANDS[band]))
    levels = np.arange(0, tables.heights[-1] + LEVEL_STEP, LEVEL_STEP)
    haze = np.array(condition.haze)

    def by_level(table: Values, axes: tuple[Values, ...], wanted: tuple[Values, ...]) -> Values:
        chosen = _blended(np.moveaxis(table[bands], 1, -1), (tables.hazes,), (haze,))
        known = np.moveaxis(_blended(np.log(chosen), axes, wanted), 1, -1)
        return np.moveaxis(np.exp(_blended(known, (tables.heights,), (levels,))), -1, 0)

    def crossing(table: Values, slants: Values) -> Values:
        slant = np.cos(np.radians(tables.zeniths))
        depths = by_level(
            np.maximum(-np.log(table), THINNEST) * slant, (tables.zeniths,), (slants,)
        )
        return np.exp(-depths / np.cos(np.radians(np.minimum(slants, tables.zeniths[-1]))))

    zeniths, views = angles.zeniths, angles.views
    lowest = float(np.cos(np.radians(tables.zeniths[-1])))
    fade = np.clip(np.cos(np.radians(zeniths)) / lowest, 0, 1)
    masses = _air_mass(zeniths) + _air_mass(views)
    sunlight = tables.sunlight[bands, None] / np.pi * fade
    down, up = crossing(tables.directs, zeniths), crossing(tables.directs, views)
    towards = np.cos(np.radians(tables.views))[:, None]
    scattered = by_level(
        tables.paths * towards,
        (tables.zeniths, tables.views, tables.azimuths),
        (zeniths, views, angles.azimuths),
    ) / np.cos(np.radians(np.minimum(views, tables.views[-1])))
    slices = -np.diff(scattered, axis=0, append=0)
    middles = levels + LEVEL_STEP / 2
    slices *= _through_gases(tables, bands, condition.vapor, middles, masses)
    paths = np.cumsum(slices[::-1], axis=0)[::-1]
    through = _through_gases(tables, bands, condition.vapor, levels, masses)
    flat = np.maximum(np.cos(np.radians(zeniths)), lowest)
    return AirAbove(
        paths=sunlight * paths,
        directs=sunlight * down * up * through,
        blurs=crossing(tables.totals, views) / up - 1,
        skies=flat * (crossing(tables.totals, zeniths) / down - 1),
        returns=by_level(tables.returns, (), ())[..., None],
    )
