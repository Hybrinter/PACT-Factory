"""Cutting pieces of real land out of public maps (SIM-004, SIM-015).

Sentinel-2 photographed the colors, and the European Space Agency already took the air out of them
(level 2A). The heights are those of the Copernicus model at 90 m. They count from the geoid, which
is the level of the sea, so the height of the geoid above the ellipsoid is added here, once.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import rasterio
from numpy.typing import NDArray
from rasterio.transform import Affine, from_origin
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds

from pact.bench.world.air import sun_at
from pact.bench.world.ground import WHITE, Ground
from pact.bench.world.sightlines import compass
from pact.bench.world.terrain import Terrain
from pact.common.contracts.units import Degrees, Seconds

PHOTO_BANDS = ("B02", "B03", "B04", "B8A", "B11")
CLASSES = "SCL"
WATER_CLASS = 6
WGS84 = "EPSG:4326"

type Values = NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True)
class Area:
    """A grid of places.

    Attributes:
        south: The latitude of its first row.
        west: The longitude of its first column.
        row_spacing: From one row to the next one, northwards.
        column_spacing: From one column to the next one, eastwards.
        rows: How many there are.
        columns: How many there are.
    """

    south: Degrees
    west: Degrees
    row_spacing: Degrees
    column_spacing: Degrees
    rows: int
    columns: int


def _placed(area: Area) -> Affine:
    """Place the grid on a map that begins in the north, with points in the middle of its cells."""
    down, across = float(area.row_spacing), float(area.column_spacing)
    north = float(area.south) + (area.rows - 0.5) * down
    return from_origin(float(area.west) - across / 2, north, across, down)


def sampled(
    address: str, area: Area, read: Callable[[Values], Values] = np.asarray, *, spread: bool = True
) -> Values:
    """Read a map at the points of a grid.

    Args:
        address: Of a file that GDAL can open, also `/vsicurl/https://...`.
        area: The grid.
        read: Turns the numbers of the map into others before they are mixed.
        spread: Whether to average over the cell of a point, for maps that are finer than the grid,
            or to draw a straight line between the points of the map.

    Returns:
        One value for each point, the south first.

    Raises:
        OSError: If the map cannot be read.
        ValueError: If the map does not reach over the whole grid.
    """
    found = np.full((area.rows, area.columns), np.nan)
    with rasterio.open(address) as source:
        corners = rasterio.warp.transform_bounds(
            WGS84, source.crs, *rasterio.transform.array_bounds(*found.shape, _placed(area))
        )
        edge = 2 * max(source.res)
        west, south, east, north = corners
        window = from_bounds(west - edge, south - edge, east + edge, north + edge, source.transform)
        window = window.round_offsets().round_lengths(op="ceil")
        part = source.read(1, window=window, boundless=True, masked=True)
        reproject(
            read(np.ma.filled(part.astype(np.float64), np.nan)),
            found,
            src_transform=source.window_transform(window),
            src_crs=source.crs,
            src_nodata=np.nan,
            dst_transform=_placed(area),
            dst_crs=WGS84,
            dst_nodata=np.nan,
            resampling=Resampling.average if spread else Resampling.bilinear,
        )
    if np.isnan(found).any():
        raise ValueError(f"{address} does not reach over the whole grid")
    return found[::-1]


def _water(kinds: Values) -> Values:
    """Mark the water on a map of kinds of land."""
    return np.where(kinds == WATER_CLASS, float(WHITE), 0.0)


def photographed(folder: str, taken_at: Seconds, area: Area) -> Ground:
    """Cut a piece out of a photograph of Sentinel-2, without the glitter of the Sun on water.

    Clean water reflects nothing at 1610 nm, so what it shows there is glitter, which is as bright
    in the other bands. The typical value is taken, as banks reach into some points.

    Args:
        folder: The address of the scene, which holds one file for each band.
        taken_at: When it was taken, since 1970.
        area: The piece.

    Returns:
        What the land reflects, and where the Sun stood.

    Raises:
        OSError: If a file cannot be read.
        ValueError: If the photograph does not reach over the whole piece.
    """
    shares = np.stack([sampled(f"{folder}/{band}.tif", area) for band in PHOTO_BANDS], axis=-1)
    water = sampled(f"{folder}/{CLASSES}.tif", area, _water)[..., None]
    open_water = water[..., 0] == WHITE
    if open_water.any():
        shares -= np.median(shares[open_water, -1]) * water / WHITE
    middle = (
        np.array([float(area.south) + area.rows / 2 * float(area.row_spacing)]),
        np.array([float(area.west) + area.columns / 2 * float(area.column_spacing)]),
    )
    up = compass(*middle)[0, 2] @ sun_at(taken_at).direction
    return Ground(
        south=area.south,
        west=area.west,
        row_spacing=area.row_spacing,
        column_spacing=area.column_spacing,
        shares=np.concatenate([shares, water], axis=-1).round().clip(0, 65535).astype(np.uint16),
        zenith=Degrees(float(np.degrees(np.arccos(up)))),
    )


def measured_heights(model: str, geoid: str, area: Area) -> Terrain:
    """Cut a piece out of a model of heights.

    Args:
        model: The address of the heights above the geoid.
        geoid: The address of the heights of the geoid above the ellipsoid.
        area: The piece.

    Returns:
        Heights above the ellipsoid.

    Raises:
        OSError: If a file cannot be read.
        ValueError: If a file does not reach over the whole piece.
    """
    heights = sampled(model, area, spread=False) + sampled(geoid, area, spread=False)
    return Terrain(
        south=area.south,
        west=area.west,
        row_spacing=area.row_spacing,
        column_spacing=area.column_spacing,
        heights=heights.astype(np.float32),
    )


def grid_text(piece: Terrain | Ground) -> str:
    """Write a piece of land as `read_terrain` and `read_ground` read it.

    Args:
        piece: Its heights are rounded to 10 cm.

    Returns:
        The names, the numbers, and one line for each row of each layer.
    """
    numbers = {
        "south": piece.south,
        "west": piece.west,
        "row_spacing": piece.row_spacing,
        "column_spacing": piece.column_spacing,
    }
    if isinstance(piece, Ground):
        numbers["zenith"] = piece.zenith
        rows = np.concatenate(np.moveaxis(piece.shares, -1, 0))
        height = piece.shares.shape[0]
    else:
        rows = piece.heights.astype(np.float64).round(1)
        height = rows.shape[0]
    lines = [
        ",".join([*numbers, "rows"]),
        ",".join([*(f"{float(one):.10g}" for one in numbers.values()), f"{height}"]),
        *(",".join(f"{one:.6g}" for one in row) for row in rows.tolist()),
    ]
    return "\n".join(lines) + "\n"
