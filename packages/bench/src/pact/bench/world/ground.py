"""Real ground without any light on it, and how it reflects light (SIM-004, SIM-015).

Ground reflects more light back towards the Sun than to the other side, because there one sees no
shadows. Two kernels describe this, Ross-Thick for leaves and Li-Sparse for everything that casts
shadows, with one mixture for all land (Roy et al. 2016). Water shows the Sun as a glitter that the
wind spreads (Cox and Munk 1954).
"""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from pact.bench.world.air import SkyAngles
from pact.bench.world.terrain import METERS_PER_DEGREE, read_grid
from pact.common.contracts.images import Band
from pact.common.contracts.units import Degrees, MetersPerSecond

MEASURED_BANDS = 5
WHITE = 10_000
NEIGHBORHOOD = 500.0
ISOTROPIC = np.array([0.0774, 0.1306, 0.1690, 0.3093, 0.3430])
SHADOWS = np.array([0.0079, 0.0178, 0.0227, 0.0330, 0.0453])
LEAVES = np.array([0.0372, 0.0580, 0.0574, 0.1535, 0.1154])
MEASURED_SWIR_NM = (865.0, 1610.0)
SWIR_NM = np.array([940.0, 1040.0, 1130.0, 1245.0, 1415.0, 1600.0])
WATER_INDEX = 1.33
CALM_SPREAD, WIND_SPREAD = 0.003, 0.00512
CROWN_HEIGHT = 2.0
STEEPEST = 85.0

type Values = NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Ground:
    """What a piece of land reflects, on an even grid.

    Attributes:
        south: The latitude of the first row.
        west: The longitude of the first column.
        row_spacing: From one row to the next one, northwards.
        column_spacing: From one column to the next one, eastwards.
        shares: How much light it reflects, in parts of 10,000, as Sentinel-2 saw it from above.
            Axes: row, column, and then blue, green, red, 865 nm, 1610 nm and last the share of
            water, in parts of 10,000 as well.
        zenith: How far the Sun was from straight up when it was photographed.
    """

    south: Degrees
    west: Degrees
    row_spacing: Degrees
    column_spacing: Degrees
    shares: NDArray[np.uint16]
    zenith: Degrees


def read_ground(text: str) -> Ground:
    """Read what a piece of land reflects.

    Args:
        text: The contents of a file that `pact-scenery` wrote.

    Returns:
        The shares, with their place.

    Raises:
        ValueError: If a line is missing or damaged.
    """
    numbers, layers = read_grid(text)
    return Ground(
        south=Degrees(numbers["south"]),
        west=Degrees(numbers["west"]),
        row_spacing=Degrees(numbers["row_spacing"]),
        column_spacing=Degrees(numbers["column_spacing"]),
        shares=np.ascontiguousarray(np.moveaxis(layers, 0, -1), dtype=np.uint16),
        zenith=Degrees(numbers["zenith"]),
    )


def surroundings(ground: Ground) -> Ground:
    """Average the land over blocks, as air mixes the light of a whole neighborhood.

    Args:
        ground: In detail.

    Returns:
        One point for each block of about `NEIGHBORHOOD`, in its middle. It reaches one block
        further on every side, where the edge goes on.
    """
    shrink = float(np.cos(np.radians(float(ground.south))))
    down, across = float(ground.row_spacing), float(ground.column_spacing)
    rows = max(1, round(NEIGHBORHOOD / (down * METERS_PER_DEGREE)))
    columns = max(1, round(NEIGHBORHOOD / (across * METERS_PER_DEGREE * shrink)))
    size = ground.shares.shape
    more = (rows, rows - size[0] % rows + rows), (columns, columns - size[1] % columns + columns)
    wider = np.pad(ground.shares, (*more, (0, 0)), mode="edge")
    blocks = wider.reshape(wider.shape[0] // rows, rows, -1, columns, size[2])
    return replace(
        ground,
        south=Degrees(float(ground.south) - (rows + 1) / 2 * down),
        west=Degrees(float(ground.west) - (columns + 1) / 2 * across),
        row_spacing=Degrees(rows * down),
        column_spacing=Degrees(columns * across),
        shares=blocks.mean(axis=(1, 3)).round().astype(np.uint16),
    )


def narrow_shares(shares: NDArray[np.float32], band: Band) -> NDArray[np.float32]:
    """Turn what Sentinel-2 measured into the narrow bands of one of our cameras.

    The infrared ones lie on a straight line between two measured ones. Plants reflect less than
    that around 970, 1200 and 1450 nm, because of the water in their leaves. The library of ground
    will bring a better fit.

    Args:
        shares: In the last axis at least the five bands of `Ground`.
        band: The camera.

    Returns:
        The same, with the narrow bands of the camera in the last axis.
    """
    if band is Band.VISIBLE:
        return shares[..., :3]
    first, last = MEASURED_SWIR_NM
    way = (SWIR_NM - first) / (last - first)
    return np.matmul(shares[..., 3:5], np.stack([1 - way, way]).astype(np.float32))


def _kernels(angles: SkyAngles) -> tuple[Values, Values]:
    """Compute the kernels of leaves and of shadows, both 0 if Sun and station stand overhead."""
    sun, eye = (np.radians(np.minimum(one, STEEPEST)) for one in (angles.zeniths, angles.views))
    apart = np.radians(180 - angles.azimuths)
    between = np.cos(sun) * np.cos(eye) + np.sin(sun) * np.sin(eye) * np.cos(apart)
    phase = np.arccos(np.clip(between, -1, 1))
    leaves = ((np.pi / 2 - phase) * between + np.sin(phase)) / (np.cos(sun) + np.cos(eye))
    slants = 1 / np.cos(sun) + 1 / np.cos(eye)
    off = np.tan(sun) ** 2 + np.tan(eye) ** 2 - 2 * np.tan(sun) * np.tan(eye) * np.cos(apart)
    aside = (np.tan(sun) * np.tan(eye) * np.sin(apart)) ** 2
    overlap = np.arccos(np.clip(CROWN_HEIGHT * np.sqrt(np.maximum(off, 0) + aside) / slants, 0, 1))
    shared = (overlap - np.sin(overlap) * np.cos(overlap)) * slants / np.pi
    shadows = shared - slants + (1 + between) / (2 * np.cos(sun) * np.cos(eye))
    return leaves - np.pi / 4, shadows


def glare(angles: SkyAngles, seen: Degrees) -> Values:
    """Compare how much land reflects towards the station with what it did when photographed.

    Args:
        angles: Where Sun and station stand.
        seen: How far the Sun was from straight up in the photograph, which looked straight down.

    Returns:
        A factor for each direction in the first axis and each measured band in the second, never
        below 0. The formula behind it was made for higher Suns than 6 degrees.
    """
    then = SkyAngles(zeniths=np.array([float(seen)]), views=np.zeros(1), azimuths=np.zeros(1))
    now, before = (
        ISOTROPIC + leaves[:, None] * LEAVES + shadows[:, None] * SHADOWS
        for leaves, shadows in map(_kernels, (angles, then))
    )
    return np.maximum(now / before, 0)


def glitter(angles: SkyAngles, wind: MetersPerSecond) -> Values:
    """Work out how much sunlight the waves of open water throw towards the station.

    Args:
        angles: Where Sun and station stand.
        wind: How fast it blows 10 m above the water. It tilts the waves.

    Returns:
        The share of light that a flat matt surface would have to reflect to look as bright.
    """
    sun, eye = (np.radians(np.minimum(one, STEEPEST)) for one in (angles.zeniths, angles.views))
    apart = np.radians(180 - angles.azimuths)
    between = np.cos(sun) * np.cos(eye) + np.sin(sun) * np.sin(eye) * np.cos(apart)
    meeting = np.arccos(np.clip(between, -1, 1)) / 2
    tilt = (np.cos(sun) + np.cos(eye)) / (2 * np.cos(meeting))
    spread = CALM_SPREAD + WIND_SPREAD * float(wind)
    facing = np.exp((1 - 1 / tilt**2) / spread) / (np.pi * spread)
    inside = np.sqrt(WATER_INDEX**2 - np.sin(meeting) ** 2)
    across = (np.cos(meeting) - inside) / (np.cos(meeting) + inside)
    along = (WATER_INDEX**2 * np.cos(meeting) - inside) / (
        WATER_INDEX**2 * np.cos(meeting) + inside
    )
    mirrored = (across**2 + along**2) / 2
    share: Values = np.pi * mirrored * facing / (4 * np.cos(sun) * np.cos(eye) * tilt**4)
    return share
