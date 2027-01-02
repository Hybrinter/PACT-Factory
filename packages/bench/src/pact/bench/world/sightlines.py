"""From pixels to places on the ground and back, by geometry that flight does not share (SIM-001).

An image is described as if looking along the view with the front of the experiment at the top and
its starboard side to the right. Pixel (0, 0) is the upper left one, and its middle is at row 0 and
column 0. The gimbal points at the middle of the image. The bending of light in the air is left
out; it moves a place by a few meters at most.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pact.bench.world.orbit import ExperimentState
from pact.bench.world.scene import ImagePlaces, TrueView
from pact.bench.world.terrain import (
    LINES_AT_ONCE,
    FallingLines,
    Terrain,
    UnpreparedGroundError,
    first_hits,
    places_on,
)
from pact.common.contracts.orbit import Position
from pact.common.contracts.units import Degrees, Meters, Pixels

EQUATOR_RADIUS = 6_378_137.0
POLE_RADIUS = 6_356_752.314245
FLATNESS = 1 - (POLE_RADIUS / EQUATOR_RADIUS) ** 2
EXACT_LINES = (65, 129)
NODE_SPACING = 4
MARGIN = 8
BLOCK = 32
LARGEST_BEND_PIXELS = 0.25

type Vectors = NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GroundPlaces:
    """Where lines of sight meet the ground.

    Attributes:
        north: How many degrees of latitude from the first row of the terrain.
        east: How many degrees of longitude from its first column.
        heights: In meters above the WGS84 ellipsoid.
    """

    north: NDArray[np.float32]
    east: NDArray[np.float32]
    heights: NDArray[np.float32]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TracedView:
    """One view with its lines of sight followed to the ground, for every fourth pixel.

    Attributes:
        terrain: What they met.
        lines: The same lines, each from the highest to the lowest place of the terrain.
        hits: Where each of them ends: degrees to the north and to the east, and the height, as in
            `GroundPlaces`. The three stand in the first axis.
        is_broken: For each cell between four of them, whether the ground is bent or torn there, as
            behind a ridge. Lines in such a cell are followed by themselves.
    """

    terrain: Terrain
    lines: FallingLines
    hits: NDArray[np.float32]
    is_broken: NDArray[np.bool_]


def _axes(experiment: ExperimentState) -> Vectors:
    """Find forward, starboard and down of the experiment, as the columns of a matrix."""
    place, speed = experiment.station.position, experiment.station.velocity
    down = -np.array([float(place.x), float(place.y), float(place.z)])
    down /= np.linalg.norm(down)
    starboard = np.cross(down, [float(speed.x), float(speed.y), float(speed.z)])
    starboard /= np.linalg.norm(starboard)
    level = np.stack([np.cross(starboard, down), starboard, down], axis=1)
    turn = experiment.attitude
    w, v = turn.w, np.array([turn.x, turn.y, turn.z])
    cross = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    turned: Vectors = level @ (np.eye(3) + 2 * w * cross + 2 * cross @ cross)
    return turned


def _camera(view: TrueView) -> tuple[Vectors, Vectors]:
    """Find the eye, and as rows of a matrix the top, the right side and the middle of the image."""
    forward, starboard, down = _axes(view.experiment).T
    angle = float(view.gimbal_angle)
    into = np.cos(angle) * forward + np.sin(angle) * down
    top = np.sin(angle) * forward - np.cos(angle) * down
    eye = view.experiment.station.position
    return np.array([float(eye.x), float(eye.y), float(eye.z)]), np.stack([top, starboard, into])


def _geodetic(places: Vectors) -> tuple[Vectors, Vectors]:
    """Turn places near the ground into latitudes and longitudes, by Bowring's formula."""
    x, y, z = np.moveaxis(places, -1, 0)
    across = np.hypot(x, y)
    slant = np.arctan2(z * EQUATOR_RADIUS, across * POLE_RADIUS)
    latitude = np.arctan2(
        z + FLATNESS / (1 - FLATNESS) * POLE_RADIUS * np.sin(slant) ** 3,
        across - FLATNESS * EQUATOR_RADIUS * np.cos(slant) ** 3,
    )
    return np.degrees(latitude), np.degrees(np.arctan2(y, x))


def earth_places(latitudes: Vectors, longitudes: Vectors, heights: Vectors) -> Vectors:
    """Turn latitudes and longitudes into places on the turning Earth.

    Args:
        latitudes: In degrees.
        longitudes: In degrees.
        heights: In meters above the ellipsoid.

    Returns:
        Meters along the axes of the Earth (ITRF), in the last axis.
    """
    north, east = np.radians(latitudes), np.radians(longitudes)
    bend = EQUATOR_RADIUS / np.sqrt(1 - FLATNESS * np.sin(north) ** 2)
    across = (bend + heights) * np.cos(north)
    up = (bend * (1 - FLATNESS) + heights) * np.sin(north)
    return np.stack([across * np.cos(east), across * np.sin(east), up], axis=-1)


def compass(latitudes: Vectors, longitudes: Vectors) -> Vectors:
    """Find which ways east, north and up point at some places.

    Args:
        latitudes: In degrees.
        longitudes: In degrees.

    Returns:
        Three unit vectors on the axes of the Earth (ITRF). The last two axes are east, north and
        up, and the axis of the Earth.
    """
    north, east = np.radians(latitudes), np.radians(longitudes)
    none = np.zeros_like(north)
    return np.stack(
        [
            np.stack([-np.sin(east), np.cos(east), none], axis=-1),
            np.stack(
                [-np.sin(north) * np.cos(east), -np.sin(north) * np.sin(east), np.cos(north)],
                axis=-1,
            ),
            np.stack(
                [np.cos(north) * np.cos(east), np.cos(north) * np.sin(east), np.sin(north)],
                axis=-1,
            ),
        ],
        axis=-2,
    )


def _at_height(eye: Vectors, directions: Vectors, height: Meters) -> Vectors:
    """Follow lines of sight down to a height above the ellipsoid."""
    radii = np.array([EQUATOR_RADIUS, EQUATOR_RADIUS, POLE_RADIUS]) + float(height)
    start, course = eye / radii, directions / radii
    square = np.sum(course**2, axis=-1)
    approach = course @ start
    room = approach**2 - square * (float(start @ start) - 1)
    if (room < 0).any() or (approach >= 0).any():
        raise UnpreparedGroundError("a line of sight passes the Earth by")
    places: Vectors = eye + ((-approach - np.sqrt(room)) / square)[..., None] * directions
    return places


def _blend(wanted: Vectors, known: Vectors) -> Vectors:
    """Make the matrix that turns values at evenly spaced places into those between them."""
    along = (wanted - known[0]) / (known[1] - known[0])
    first = np.clip(along.astype(np.int64), 0, len(known) - 2)
    matrix = np.zeros((len(wanted), len(known)))
    matrix[np.arange(len(wanted)), first] = 1 - (along - first)
    matrix[np.arange(len(wanted)), first + 1] = along - first
    return matrix


def _part(lines: FallingLines, rows: slice, columns: slice) -> FallingLines:
    """Keep some of the lines."""
    return FallingLines(
        top=lines.top,
        bottom=lines.bottom,
        rows=lines.rows[:, rows, columns],
        columns=lines.columns[:, rows, columns],
    )


def _lines(view: TrueView, terrain: Terrain, rows: Vectors, columns: Vectors) -> FallingLines:
    """Find where the lines of sight of a grid of pixels come down through the terrain's layer."""
    bottom = float(terrain.heights.min()) - 1
    top = float(terrain.heights.max()) + 1
    eye, camera = _camera(view)
    exact_rows = np.linspace(rows[0], rows[-1], EXACT_LINES[0])
    exact_columns = np.linspace(columns[0], columns[-1], EXACT_LINES[1])
    focal_length = float(view.optics.focal_length)
    upwards = ((view.optics.height - 1) / 2 - exact_rows)[:, None, None] / focal_length
    sideways = (exact_columns - (view.optics.width - 1) / 2)[None, :, None] / focal_length
    directions = upwards * camera[0] + sideways * camera[1] + camera[2]
    places = np.stack(
        [
            _at_height(eye, directions, Meters(height))
            for height in (bottom, (bottom + top) / 2, top)
        ]
    )
    latitudes, longitudes = _geodetic(places)
    down, across = _blend(rows, exact_rows), _blend(columns, exact_columns).T
    middle = float(longitudes[1, EXACT_LINES[0] // 2, EXACT_LINES[1] // 2])
    eastwards = (middle - float(terrain.west)) % 360 + (longitudes - middle + 180) % 360 - 180
    return FallingLines(
        top=Meters(top),
        bottom=Meters(bottom),
        rows=down @ ((latitudes - float(terrain.south)) / float(terrain.row_spacing)) @ across,
        columns=down @ (eastwards / float(terrain.column_spacing)) @ across,
    )


def _ends(terrain: Terrain, lines: FallingLines, shares: Vectors) -> NDArray[np.float32]:
    """Turn shares of the way into degrees from the corner of the terrain, and heights."""
    return np.stack(
        [
            places_on(lines.rows, shares) * float(terrain.row_spacing),
            places_on(lines.columns, shares) * float(terrain.column_spacing),
            float(lines.bottom) + shares * float(lines.top - lines.bottom),
        ]
    ).astype(np.float32)


def _followed(terrain: Terrain, lines: FallingLines) -> NDArray[np.float32]:
    """Follow a grid of lines to the ground, block by block, as most blocks are nearly flat."""
    height, width = lines.rows.shape[1:]
    shares = np.empty((height, width))
    for row in range(0, height, BLOCK):
        for column in range(0, width, BLOCK):
            block = slice(row, row + BLOCK), slice(column, column + BLOCK)
            shares[block] = first_hits(terrain, _part(lines, *block))
    return _ends(terrain, lines, shares)


def trace(view: TrueView, terrain: Terrain) -> TracedView:
    """Follow every fourth line of sight to the ground, and find where that is not enough.

    A peak that is narrower than four pixels can be missed. So the points of the terrain should lie
    at least that far apart, as those of a 90 m grid do from above.

    Args:
        view: From where, when and in which direction. All of it has to show the Earth.
        terrain: It has to reach as far as the lines of sight at the height of its highest place.

    Returns:
        The view, ready for `ground_at`. It reaches 8 pixels beyond the image on every side, so that
        a camera can blur its edges.

    Raises:
        UnpreparedGroundError: If a line of sight leaves the terrain or passes the Earth by.
    """
    rows, columns = (
        NODE_SPACING * np.arange(-(MARGIN // NODE_SPACING), (size + MARGIN) // NODE_SPACING + 2.0)
        for size in (view.optics.height, view.optics.width)
    )
    lines = _lines(view, terrain, rows, columns)
    hits = _followed(terrain, lines)
    between = _lines(view, terrain, rows[:-1] + NODE_SPACING / 2, columns[:-1] + NODE_SPACING / 2)
    middles = _followed(terrain, between)
    mean = (hits[:, :-1, :-1] + hits[:, 1:, :-1] + hits[:, :-1, 1:] + hits[:, 1:, 1:]) / 4
    bend = np.hypot(middles[0] - mean[0], middles[1] - mean[1])
    pixel = np.median(np.hypot(*np.diff(hits[:2], axis=1))) / NODE_SPACING
    is_broken = bend > LARGEST_BEND_PIXELS * pixel
    return TracedView(terrain=terrain, lines=lines, hits=hits, is_broken=is_broken)


def _mix[Values: (NDArray[np.float32], NDArray[np.float64])](
    values: Values, at: NDArray[np.int64], down: Values, across: Values
) -> Values:
    """Read values between four neighbors of a grid. The last two axes of `values` are the grid."""
    flat, width = values.reshape(*values.shape[:-2], -1), values.shape[-1]
    left, right = flat.take(at, axis=-1), flat.take(at + width, axis=-1)
    left += (flat.take(at + 1, axis=-1) - left) * across
    right += (flat.take(at + width + 1, axis=-1) - right) * across
    left += (right - left) * down
    return left


def ground_at(traced: TracedView, rows: ImagePlaces, columns: ImagePlaces) -> GroundPlaces:
    """Find what any points of the image show.

    Args:
        traced: The view.
        rows: Where in the image; whole numbers are the middle of a pixel.
        columns: The same shape as `rows`.

    Returns:
        The places, in the shape of `rows`. A ridge hides what lies behind it.

    Raises:
        ValueError: If a point lies more than 8 pixels outside the image.
    """
    height, width = traced.hits.shape[1:]
    down = (rows.astype(np.float32).ravel() + MARGIN) / NODE_SPACING
    across = (columns.astype(np.float32).ravel() + MARGIN) / NODE_SPACING
    if min(down.min(), across.min()) < 0 or down.max() > height - 2 or across.max() > width - 2:
        raise ValueError(f"points lie more than {MARGIN} pixels outside the image")
    first, left = down.astype(np.int64), across.astype(np.int64)
    alone = np.flatnonzero(traced.is_broken[first, left])
    alone = alone[np.argsort(left[alone])]
    at = first * width + left
    below, beside = (down - first).astype(np.float32), (across - left).astype(np.float32)
    places = _mix(traced.hits, at, below, beside)
    terrain, lines = traced.terrain, traced.lines
    for start in range(0, len(alone), LINES_AT_ONCE):
        some = alone[start : start + LINES_AT_ONCE]
        exact = below[some].astype(np.float64), beside[some].astype(np.float64)
        part = FallingLines(
            top=lines.top,
            bottom=lines.bottom,
            rows=_mix(lines.rows, at[some], *exact),
            columns=_mix(lines.columns, at[some], *exact),
        )
        places[:, some] = _ends(terrain, part, first_hits(terrain, part))
    north, east, heights = places.reshape(3, *rows.shape)
    return GroundPlaces(north=north, east=east, heights=heights)


def geodetic(place: Position) -> tuple[Degrees, Degrees]:
    """Find the latitude and longitude of a place.

    Args:
        place: Near the ground.

    Returns:
        Both in degrees, exact to less than a millimeter on the ground.
    """
    north, east = _geodetic(np.array([float(place.x), float(place.y), float(place.z)]))
    return Degrees(float(north)), Degrees(float(east))


def pixels_of(view: TrueView, places: Vectors) -> tuple[Vectors, Vectors]:
    """Find where places show up in an image, also beside it. What may hide them does not count.

    Args:
        view: From where, when and in which direction.
        places: On the axes of the Earth (ITRF), one row for each.

    Returns:
        Row and column of each place, not a number if it lies behind the camera. And how both change
        per meter that the place moves along each of the three axes.
    """
    eye, camera = _camera(view)
    above, right, ahead = (camera @ (places - eye).T)[:, :, None]
    distance = np.where(ahead > 0, ahead, np.nan)
    focal_length, optics = float(view.optics.focal_length), view.optics
    middle = (optics.height - 1) / 2, (optics.width - 1) / 2
    down, aside = -focal_length * above / distance, focal_length * right / distance
    pixels = np.concatenate([middle[0] + down, middle[1] + aside], axis=-1)
    changes = np.stack(
        [
            (-focal_length * camera[0] - down * camera[2]) / distance,
            (focal_length * camera[1] - aside * camera[2]) / distance,
        ],
        axis=1,
    )
    return pixels, changes


def places_at(view: TrueView, rows: Vectors, columns: Vectors, height: Meters) -> Vectors:
    """Find where lines of sight come down to a height.

    Args:
        view: From where, when and in which direction.
        rows: Where in the image, in one axis.
        columns: The same shape as `rows`.
        height: Above the ellipsoid.

    Returns:
        Places on the axes of the Earth (ITRF), one row for each line.

    Raises:
        UnpreparedGroundError: If a line passes the Earth by.
    """
    eye, camera = _camera(view)
    optics = view.optics
    down, aside = rows - (optics.height - 1) / 2, columns - (optics.width - 1) / 2
    ahead = np.full_like(down, float(optics.focal_length))
    return _at_height(eye, np.stack([-down, aside, ahead], axis=-1) @ camera, height)


def appears_at(place: Position, view: TrueView) -> tuple[Pixels, Pixels] | None:
    """Find where a place shows up in an image. What may hide it does not count.

    Args:
        place: On the ground or above it.
        view: From where, when and in which direction.

    Returns:
        The row and column, or nothing if the place is outside the image or behind the horizon.
    """
    eye, camera = _camera(view)
    target = np.array([float(place.x), float(place.y), float(place.z)])
    up = target / np.array([EQUATOR_RADIUS, EQUATOR_RADIUS, POLE_RADIUS]) ** 2
    if float(camera[2] @ (target - eye)) <= 0 or float((target - eye) @ up) >= 0:
        return None
    row, column = pixels_of(view, target[None])[0][0].tolist()
    height, width = view.optics.height, view.optics.width
    if abs(2 * row - height + 1) > height or abs(2 * column - width + 1) > width:
        return None
    return Pixels(row), Pixels(column)
