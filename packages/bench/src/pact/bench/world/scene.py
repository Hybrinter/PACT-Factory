"""What there is to see on the ground, and where it appears in an image.

The ground is a smooth random pattern, clouds are plain squares, and a plume is a streak that gets
wider and fainter downwind. That is enough to join the parts, but it does not look real. The cameras
know a scene only through `brightness`, so a more realistic one can take its place.

Images are described as if looking along the view with ram at the top and starboard to the right.
The upper left corner is row 0, column 0, so the center of the first pixel is at 0.5, 0.5. The
gimbal points at the middle of the image.
"""

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pact.common.contracts.images import ImagePixels
from pact.common.contracts.orbit import Position, StationState, Velocity
from pact.common.contracts.units import Meters, Pixels, Radians, Seconds, Unitless

type _Vector = NDArray[np.float64]
type Directions = NDArray[np.float64]

COLORS = ("red", "green", "blue", "swir")
_EQUATOR_RADIUS = 6378137.0
_POLE_RADIUS = 6356752.314245
_CLOUD_SIZE = 2500.0
_PATTERN = ((Meters(16_000.0), 0.5), (Meters(4_500.0), 0.3), (Meters(1_200.0), 0.2))
_DARK_GROUND = np.array([0.07, 0.11, 0.08, 0.13])
_BRIGHT_GROUND = np.array([0.26, 0.21, 0.16, 0.36])
_STEAM = np.array([0.78, 0.78, 0.78, 0.62])
_SMOKE = np.array([0.03, 0.03, 0.03, 0.03])
_CLOUD = np.array([0.80, 0.80, 0.82, 0.70])
_SOURCE_WIDTH = 120.0
_WIDENING = 0.13


@dataclass(frozen=True, slots=True, kw_only=True)
class TruePlume:
    """A plume that really exists.

    Attributes:
        source: Where it leaves the ground, which may be a mountain. The plume stays at that height.
        starts_at: When it appears, in true UTC.
        ends_at: When it is gone.
        length: From its source downwind.
        heading: The direction that it drifts to, clockwise from north.
        contrast: How much it hides the ground at its source: 1 is dense white steam, -1 is dense
            dark smoke, and 0 is invisible.
    """

    source: Position
    starts_at: Seconds
    ends_at: Seconds
    length: Meters
    heading: Radians
    contrast: Unitless


@dataclass(frozen=True, slots=True, kw_only=True)
class Scene:
    """The whole simulated ground.

    Attributes:
        plumes: All that appear at some time.
        cloud_cover: The share of the ground hidden by clouds, from 0 to 1.
        seed: Decides the look of the ground and the clouds.
    """

    plumes: tuple[TruePlume, ...]
    cloud_cover: Unitless
    seed: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Optics:
    """One simulated camera, as a pinhole.

    Attributes:
        height: Rows of the sensor; they run along the track.
        width: Columns of the sensor; they run across the track.
        focal_length: From lens to sensor, measured in pixels.
    """

    height: int
    width: int
    focal_length: Pixels


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _View:
    """The three directions of an image: towards its top, its right side, and into it."""

    top: _Vector
    right: _Vector
    into: _Vector


def _vector(value: Position | Velocity) -> _Vector:
    """Put the three parts into an array, so that they can be used in formulas."""
    return np.array([float(value.x), float(value.y), float(value.z)])


def _unit(vector: _Vector) -> _Vector:
    """Keep the direction and make the length 1."""
    return vector / np.linalg.norm(vector)


def _reach(way: _Vector, direction: _Vector) -> Meters:
    """Measure how far a way in meters goes in a direction of length 1."""
    return Meters(float(way @ direction))


def _turn(one: _Vector, other: _Vector, angle: Radians) -> tuple[_Vector, _Vector]:
    """Turn two directions at right angles in their plane, the first towards the second."""
    cosine, sine = math.cos(angle), math.sin(angle)
    return one * cosine + other * sine, other * cosine - one * sine


def _view(station: StationState, off_nadir_angle: Radians) -> _View:
    """Work out where a camera on the gimbal looks."""
    down = _unit(-_vector(station.position))
    velocity = _vector(station.velocity)
    forward = _unit(velocity - down * float(velocity @ down))
    starboard = np.cross(down, forward)
    forward, starboard = _turn(forward, starboard, station.attitude.yaw)
    down, forward = _turn(down, forward, station.attitude.pitch)
    starboard, down = _turn(starboard, down, station.attitude.roll)
    into, top = _turn(down, forward, off_nadir_angle)
    return _View(top=top, right=starboard, into=into)


def _up_at(place: _Vector) -> _Vector:
    """Find which way is up at a place, for an Earth that is flattened at the poles."""
    return _unit(place / np.array([_EQUATOR_RADIUS, _EQUATOR_RADIUS, _POLE_RADIUS]) ** 2)


def appears_at(
    place: Position, station: StationState, off_nadir_angle: Radians, optics: Optics
) -> tuple[Pixels, Pixels] | None:
    """Find where a place shows up in an image, by geometry that flight does not share (SIM-001).

    Args:
        place: On the ground.
        station: Its true state at the exposure.
        off_nadir_angle: The true angle of the gimbal.
        optics: Of the camera in question.

    Returns:
        The row and column, or nothing if the place is outside the image or behind the horizon.
    """
    view = _view(station, off_nadir_angle)
    ground = _vector(place)
    ray = ground - _vector(station.position)
    distance = _reach(ray, view.into)
    if distance <= Meters(0.0) or _reach(ray, _up_at(ground)) >= Meters(0.0):
        return None
    middle_row, middle_column = Pixels(optics.height / 2), Pixels(optics.width / 2)
    below = optics.focal_length * (-_reach(ray, view.top) / distance)
    beside = optics.focal_length * (_reach(ray, view.right) / distance)
    if abs(below) > middle_row or abs(beside) > middle_column:
        return None
    return middle_row + below, middle_column + beside


def lines_of_sight(
    station: StationState, off_nadir_angle: Radians, optics: Optics, turned: Radians, rows: range
) -> Directions:
    """Find which way each pixel looks. A camera asks for a few rows at once, to save memory.

    Args:
        station: Its true state at the exposure.
        off_nadir_angle: The true angle of the gimbal.
        optics: Of the camera in question.
        turned: How far the camera is mounted clockwise, as seen looking along the view.
        rows: Which rows of the image.

    Returns:
        For each of these rows and each column, a direction with three parts on the axes of
        `Position`. Its length means nothing.
    """
    view = _view(station, off_nadir_angle)
    top, right = _turn(view.top, view.right, turned)
    focal_length = float(optics.focal_length)
    upwards = (optics.height / 2 - np.array(rows) - 0.5) / focal_length
    sideways = (np.arange(optics.width) + 0.5 - optics.width / 2) / focal_length
    return view.into + upwards[:, None, None] * top + sideways[None, :, None] * right


def _ground_seen(eye: _Vector, directions: Directions) -> tuple[_Vector, NDArray[np.bool_]]:
    """Follow each line of sight to sea level, and tell which ones meet the Earth at all."""
    radii = np.array([_EQUATOR_RADIUS, _EQUATOR_RADIUS, _POLE_RADIUS])
    start, course = eye / radii, directions / radii
    square = np.sum(course**2, axis=-1)
    approach = course @ start
    room = approach**2 - square * (float(start @ start) - 1)
    meets = (room >= 0) & (approach < 0)
    reach = np.where(meets, (-approach - np.sqrt(np.maximum(room, 0))) / square, 0.0)
    return eye + reach[..., None] * directions, meets


def _chance(column: _Vector, row: _Vector, seed: int) -> _Vector:
    """Draw a number for each cell of a map, from 0 to just below 1 and always the same."""
    mixed = (
        column.astype(np.int64) * 374_761_393 + row.astype(np.int64) * 668_265_263 + seed * 69_069
    ) & 0xFFFF_FFFF
    mixed = ((mixed ^ (mixed >> 13)) * 1_274_126_177) & 0xFFFF_FFFF
    return ((mixed ^ (mixed >> 16)) & 0xFFFF) / 0x1_0000


def _waves(east: _Vector, north: _Vector, size: Meters, seed: int) -> _Vector:
    """Draw smooth random hills from 0 to 1 that are about this wide."""
    cells_east, cells_north = east / float(size), north / float(size)
    column, row = np.floor(cells_east), np.floor(cells_north)
    right, up = cells_east - column, cells_north - row
    right, up = right**2 * (3 - 2 * right), up**2 * (3 - 2 * up)
    lower = _chance(column, row, seed) * (1 - right) + _chance(column + 1, row, seed) * right
    upper = (
        _chance(column, row + 1, seed) * (1 - right) + _chance(column + 1, row + 1, seed) * right
    )
    return lower * (1 - up) + upper * up


def _plume_cover(plume: TruePlume, eye: _Vector, directions: Directions) -> _Vector:
    """Tell how much of the ground a plume hides on each line of sight, from 0 to 1."""
    source = _vector(plume.source)
    up = _up_at(source)
    height = float(_reach(eye - source, up))
    east = _unit(np.array([-source[1], source[0], 0.0]))
    downwind, _ = _turn(np.cross(up, east), east, plume.heading)
    falling = np.minimum(directions @ up, -1e-12)
    spot = eye - source - (height / falling)[..., None] * directions
    along, beside = spot @ downwind, spot @ np.cross(up, downwind)
    width = _SOURCE_WIDTH + _WIDENING * np.abs(along)
    fading = np.sqrt(np.clip(1 - along / float(plume.length), 0, 1)) * (along >= 0)
    return abs(plume.contrast) * fading * np.exp(-((beside / width) ** 2))


def brightness(scene: Scene, eye: Position, directions: Directions, moment: Seconds) -> ImagePixels:
    """Tell how bright the scene is along lines of sight.

    Args:
        scene: What there is to see.
        eye: Where the lines begin, above the ground.
        directions: One for each line; the last axis holds its three parts.
        moment: In true UTC, as plumes come and go.

    Returns:
        The share of the sunlight that is reflected, from 0 for the dark sky to 1. The last axis
        holds one value for each of `COLORS`.
    """
    start = _vector(eye)
    ground, meets = _ground_seen(start, directions)
    flat = np.hypot(ground[..., 0], ground[..., 1])
    east = np.arctan2(ground[..., 1], ground[..., 0]) * _EQUATOR_RADIUS
    north = np.arctan2(ground[..., 2], flat) * _EQUATOR_RADIUS
    pattern = np.zeros(flat.shape)
    for number, (size, share) in enumerate(_PATTERN):
        pattern += share * _waves(east, north, size, scene.seed + number)
    pattern = np.clip(2 * pattern - 0.5, 0, 1)[..., None]
    seen = _DARK_GROUND * (1 - pattern) + _BRIGHT_GROUND * pattern
    for plume in scene.plumes:
        if plume.starts_at <= moment < plume.ends_at:
            cover = _plume_cover(plume, start, directions)[..., None]
            seen = seen * (1 - cover) + (_STEAM if plume.contrast > 0 else _SMOKE) * cover
    cell_east, cell_north = np.floor(east / _CLOUD_SIZE), np.floor(north / _CLOUD_SIZE)
    clouds = _chance(cell_east, cell_north, scene.seed + len(_PATTERN)) < scene.cloud_cover
    seen = np.where(clouds[..., None], _CLOUD, seen)
    return np.where(meets[..., None], seen, 0.0).astype(np.float32)
