"""Heights of the ground, and where falling lines first meet it."""

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pact.common.contracts.units import Degrees, Meters, Unitless

METERS_PER_DEGREE = 111_320.0
HALVINGS = 2
LINES_AT_ONCE = 1024
LEAST_POINTS = 2
STEEPEST_FOR_ONE_HIT = 0.5
ROUNDS_PER_RISE = 16
FEWEST_ROUNDS = 1
NARROWINGS = 3
LAYER_MARGIN = 1e-6
LEAST_WAY = 1e-9

type Heights = NDArray[np.float32]


class UnpreparedGroundError(Exception):
    """A camera looked at land that the library does not hold. The run ends with it (SIM-015)."""


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Terrain:
    """Heights on an even grid. Between four of its points, they change evenly.

    Attributes:
        south: The latitude of the first row.
        west: The longitude of the first column.
        row_spacing: From one row to the next one, northwards.
        column_spacing: From one column to the next one, eastwards.
        heights: Above the WGS84 ellipsoid in meters, not above the sea, which lies up to 107 m
            higher or lower. At least two rows and two columns.
    """

    south: Degrees
    west: Degrees
    row_spacing: Degrees
    column_spacing: Degrees
    heights: NDArray[np.float32]

    def __post_init__(self) -> None:
        """Refuse a grid without an area, and one that would be slow to read.

        Raises:
            ValueError: If it has fewer than two rows or columns, a spacing is not positive, or the
                heights do not lie in memory row after row.
        """
        if min(self.heights.shape) < LEAST_POINTS or min(*map(float, self.spacings)) <= 0:
            raise ValueError(f"no terrain has the shape {self.heights.shape} at {self.spacings}")
        if not self.heights.flags.c_contiguous:
            raise ValueError("the heights have to lie in memory row after row")

    @property
    def spacings(self) -> tuple[Degrees, Degrees]:
        """From one row and from one column to the next one."""
        return self.row_spacing, self.column_spacing


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class FallingLines:
    """Lines that come down through the same layer of air, each given at three heights.

    Attributes:
        top: The height in meters where all of them start.
        bottom: The height where all of them end, below `top`.
        rows: Where each line is on the grid of a terrain, at the bottom, halfway and at the top.
            The three stand in the first axis. Parts of a row count.
        columns: The same for its column.
    """

    top: Meters
    bottom: Meters
    rows: NDArray[np.float64]
    columns: NDArray[np.float64]


def read_grid(text: str) -> tuple[dict[str, Unitless], NDArray[np.float32]]:
    """Read layers of numbers on a grid, as `pact-scenery` wrote them.

    Args:
        text: A line of names, a line with a number for each name, and then one line for each row of
            each layer. The number named `rows` says how many a layer has.

    Returns:
        The numbers by name, and the layers with the axes layer, row and column.

    Raises:
        ValueError: If a line is missing or damaged.
    """
    names, corner, *lines = (line.split(",") for line in text.splitlines())
    numbers = {name: float(one) for name, one in zip(names, corner, strict=True)}
    values = np.array(lines, dtype=np.float32)
    return numbers, values.reshape(-1, int(numbers["rows"]), values.shape[1])


def read_terrain(text: str) -> Terrain:
    """Read the heights of a piece of land.

    Args:
        text: The contents of a file that `pact-scenery` wrote.

    Returns:
        The heights, with their place.

    Raises:
        ValueError: If a line is missing or damaged.
    """
    numbers, layers = read_grid(text)
    return Terrain(
        south=Degrees(numbers["south"]),
        west=Degrees(numbers["west"]),
        row_spacing=Degrees(numbers["row_spacing"]),
        column_spacing=Degrees(numbers["column_spacing"]),
        heights=layers[0],
    )


def _corners(
    grid: NDArray[Any], rows: NDArray[Any], columns: NDArray[Any]
) -> tuple[NDArray[np.int64], NDArray[Any], NDArray[Any]]:
    """Find the first of the four grid points around each place, and how far it is from there."""
    height, width = grid.shape[:2]
    inside = (rows >= 0) & (rows <= height - 1) & (columns >= 0) & (columns <= width - 1)
    if not inside.all():
        raise UnpreparedGroundError(f"{np.sum(~inside)} lines of sight leave the known ground")
    first = np.minimum(rows.astype(np.int64), height - 2)
    left = np.minimum(columns.astype(np.int64), width - 2)
    down, across = rows - first.astype(rows.dtype), columns - left.astype(rows.dtype)
    return first * width + left, down, across


def between_points(
    grid: NDArray[Any], rows: NDArray[np.float32], columns: NDArray[np.float32]
) -> NDArray[np.float32]:
    """Read several values at once at any points between those of a grid.

    Args:
        grid: Its axes are row, column and value, and it lies in memory row after row.
        rows: Where on the grid, in one axis. Parts of a row count.
        columns: The same shape as `rows`.

    Returns:
        One row of values for each point.

    Raises:
        UnpreparedGroundError: If a point lies outside the grid.
    """
    at, down, across = _corners(grid, rows, columns)
    flat, width = grid.reshape(-1, grid.shape[2]), grid.shape[1]
    down, across = down[:, None], across[:, None]
    upper = flat.take(at, axis=0) * (1 - across) + flat.take(at + 1, axis=0) * across
    lower = flat.take(at + width, axis=0) * (1 - across)
    lower += flat.take(at + width + 1, axis=0) * across
    values: NDArray[np.float32] = upper * (1 - down) + lower * down
    return values


def heights_on(
    terrain: Terrain, rows: NDArray[np.float64], columns: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Read the heights at any points between those of the grid.

    Args:
        terrain: Any.
        rows: Where on the grid. Parts of a row count.
        columns: The same shape as `rows`.

    Returns:
        Meters above the ellipsoid, in the shape of `rows`.

    Raises:
        UnpreparedGroundError: If a point lies outside the grid.
    """
    at, down, across = _corners(terrain.heights, rows, columns)
    flat, width = terrain.heights.ravel(), terrain.heights.shape[1]
    upper = flat.take(at) * (1 - across) + flat.take(at + 1) * across
    lower = flat.take(at + width) * (1 - across) + flat.take(at + width + 1) * across
    return upper * (1 - down) + lower * down


def places_on(bends: NDArray[np.float64], shares: NDArray[np.float64]) -> NDArray[np.float64]:
    """Follow lines that bend slightly, because the Earth is round.

    Args:
        bends: Where each line is at the bottom, halfway and at the top, in the first axis.
        shares: How high each line has come: 0 at the bottom, 1 at the top.

    Returns:
        Where each line is, on the curve of second degree through the three places.
    """
    bottom, middle, top = bends
    curve = 2 * (bottom - 2 * middle + top)
    return bottom + shares * (top - bottom - curve + shares * curve)


def _below(terrain: Terrain, lines: FallingLines, low: Unitless, high: Unitless) -> Heights:
    """Cut out the terrain that lies below some lines between two shares of their way."""
    spans = []
    for bends, size in zip((lines.rows, lines.columns), terrain.heights.shape, strict=True):
        places = np.stack([places_on(bends, np.array(share)) for share in (low, high)])
        first, last = math.floor(places.min()), math.ceil(places.max())
        if first < 0 or last >= size:
            raise UnpreparedGroundError(f"lines of sight reach {first} to {last} of {size} cells")
        spans.append(slice(first, last + 2))
    return terrain.heights[spans[0], spans[1]]


def meeting_layer(terrain: Terrain, lines: FallingLines) -> tuple[Unitless, Unitless]:
    """Find between which heights some lines can meet the ground, as only what is below them counts.

    Args:
        terrain: Its lowest point must not lie below the bottom of the lines, nor its highest one
            above their top.
        lines: At least one, in an array of any shape.

    Returns:
        Two shares of the way from the bottom to the top. At the first, all lines are below the
        ground, and at the second one above it.

    Raises:
        UnpreparedGroundError: If a line leaves the terrain before it can meet the ground.
    """
    low, high = 0.0, 1.0
    bottom, depth = float(lines.bottom), float(lines.top - lines.bottom)
    for _ in range(NARROWINGS):
        part = _below(terrain, lines, low, high)
        low = (float(part.min()) - bottom) / depth - LAYER_MARGIN
        high = (float(part.max()) - bottom) / depth + LAYER_MARGIN
    return low, high


def steepest_rise(terrain: Terrain, lines: FallingLines, low: Unitless, high: Unitless) -> Unitless:
    """Bound how steep the ground is for some lines. Below 1, each of them can meet it only once.

    Args:
        terrain: As for `meeting_layer`.
        lines: At least one.
        low: From which share of their way on.
        high: Up to which share.

    Returns:
        How far the ground can at most rise or fall below a line while the line falls by 1.

    Raises:
        UnpreparedGroundError: If a line leaves the terrain.
    """
    part = _below(terrain, lines, low, high)
    rise = 0.0
    for axis, bends in enumerate((lines.rows, lines.columns)):
        moved = places_on(bends, np.array(high)) - places_on(bends, np.array(low))
        rise += float(np.abs(moved).max()) * float(np.abs(np.diff(part, axis=axis)).max(initial=0))
    return rise / ((high - low) * float(lines.top - lines.bottom))


def _only_hits(
    terrain: Terrain, lines: FallingLines, high: Unitless, rise: Unitless
) -> NDArray[np.float64]:
    """Close in on the one place where each line can meet ground that is not steep."""
    share = np.full(lines.rows.shape[1:], high)
    for _ in range(math.ceil(FEWEST_ROUNDS + ROUNDS_PER_RISE * rise)):
        ground = heights_on(terrain, places_on(lines.rows, share), places_on(lines.columns, share))
        share = (ground - float(lines.bottom)) / float(lines.top - lines.bottom)
    return share


def _crossings(bends: NDArray[np.float64], low: Unitless, high: Unitless) -> NDArray[np.float64]:
    """Find at which shares lines cross the rows or the columns of the grid, from the top down."""
    first, last = places_on(bends, np.array(high)), places_on(bends, np.array(low))
    way = first - last
    sign = np.copysign(1.0, way)
    steps = np.arange(np.abs(way).max() + 1).reshape(-1, *(1,) * first.ndim)
    part = (np.floor(sign * first) - steps - sign * last) / np.maximum(np.abs(way), LEAST_WAY)
    return low + (high - low) * np.clip(part, 0, 1)


def _first_hits(
    terrain: Terrain, lines: FallingLines, low: Unitless, high: Unitless
) -> NDArray[np.float64]:
    """Compare lines and ground wherever a line crosses the grid, as all crests lie on it."""
    base, depth = float(lines.bottom), float(lines.top - lines.bottom)

    def clearance(shares: NDArray[np.float64]) -> NDArray[np.float64]:
        ground = heights_on(
            terrain, places_on(lines.rows, shares), places_on(lines.columns, shares)
        )
        return base + depth * shares - ground

    crossings = [_crossings(bends, low, high) for bends in (lines.rows, lines.columns)]
    ends = [np.full_like(crossings[0][:1], share) for share in (high, low)]
    shares = -np.sort(-np.concatenate([*ends, *crossings]), axis=0)
    above = clearance(shares)
    found = np.argmax(above <= 0, axis=0)[None]
    upper, lower = (np.take_along_axis(shares, at, axis=0)[0] for at in (found - 1, found))
    over, under = (np.take_along_axis(above, at, axis=0)[0] for at in (found - 1, found))
    for _ in range(HALVINGS):
        middle = (upper + lower) / 2
        left = clearance(middle)
        upper, over = np.where(left > 0, middle, upper), np.where(left > 0, left, over)
        lower, under = np.where(left > 0, lower, middle), np.where(left > 0, under, left)
    hit: NDArray[np.float64] = upper + (lower - upper) * over / (over - under)
    return hit


def first_hits(terrain: Terrain, lines: FallingLines) -> NDArray[np.float64]:
    """Find where each line first meets the ground, so that a ridge hides what lies behind it.

    Where the ground is too steep for a single answer, lines and ground are compared at every row
    and column of the terrain that a line crosses. So no crest between two points is missed, but a
    line that grazes the middle of a twisted cell can be.

    Args:
        terrain: Its lowest point must not lie below the bottom of the lines, nor its highest one
            above their top.
        lines: At least one, in an array of any shape.

    Returns:
        For each line, the share of the way from the bottom to the top at which it ends.

    Raises:
        UnpreparedGroundError: If a line leaves the terrain before it meets the ground.
    """
    low, high = meeting_layer(terrain, lines)
    rise = steepest_rise(terrain, lines, low, high)
    if rise <= STEEPEST_FOR_ONE_HIT:
        return _only_hits(terrain, lines, high, rise)
    return _first_hits(terrain, lines, low, high)
