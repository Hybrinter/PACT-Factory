"""Lines of sight: from a pixel to a place on the ground, and from a place to a gimbal angle.

The gimbal turns about one axis only, so it can follow a place along the track but not sideways.

Gimbal angles count from the stow and belong to the experiment. Where they look depends on the
attitude of the station, and on the mount, which lifts the front of the experiment (TRK-026).
"""

import math
from dataclasses import dataclass

from pact.common.contracts.orbit import Attitude, Position, StationState
from pact.common.contracts.units import Pixels, Radians, RadiansPerSecond
from pact.common.fixed_values import MOUNT_PITCH_ANGLE


@dataclass(frozen=True, slots=True, kw_only=True)
class View:
    """What the aligned image covers, as measured on the ground before launch.

    Attributes:
        height: Rows of the image; rows run along the track.
        width: Columns of the image; columns run across the track.
        focal_length: The distance from lens to sensor, measured in pixels of this image.
    """

    height: int
    width: int
    focal_length: Pixels


def gimbal_angle_at(off_nadir_angle: Radians, attitude: Attitude) -> Radians:
    """Work out how the gimbal has to turn to look ahead at an angle from true nadir (TRK-027).

    Search mode waits at the entry angle, so the gimbal has to turn whenever the attitude changes.

    Args:
        off_nadir_angle: Between the line of sight and nadir, such as the entry angle.
        attitude: The station's. The turn of the mount comes on top of it.

    Returns:
        The gimbal angle, 45 degrees for 45 if the experiment flies level. If the station is turned
        far from that, it can lie anywhere in a full turn, so outside the gimbal's range. If the
        station has rolled so far that no angle of the gimbal looks this close to nadir, it is the
        one that looks closest.
    """
    w, x, y, z = attitude.w, attitude.x, attitude.y, attitude.z
    forward, down = 2 * (x * z - w * y), 1 - 2 * (x * x + y * y)
    closest = math.atan2(down, forward) + float(MOUNT_PITCH_ANGLE)
    level = math.cos(float(off_nadir_angle))
    across = math.sqrt(max(0.0, forward * forward + down * down - level * level))
    return Radians(math.remainder(closest - math.atan2(across, level), math.tau))


def place_in_image(
    row: Pixels, column: Pixels, station: StationState, gimbal_angle: Radians, view: View
) -> Position | None:
    """Find what a pixel shows, assuming that it lies at sea level.

    Args:
        row: Downwards from the upper edge.
        column: To the right from the left edge.
        station: At the moment of the exposure.
        gimbal_angle: Of the gimbal at the same moment.
        view: Of the image in question.

    Returns:
        Where the line of sight first meets the ground, or nothing if it passes the Earth by.
    """
    raise NotImplementedError


def angle_towards(place: Position, station: StationState) -> Radians:
    """Work out how the gimbal has to turn to bring a place to the middle row.

    Args:
        place: On the ground.
        station: At the moment in question. Its attitude counts.

    Returns:
        The gimbal angle. It can lie outside the gimbal's range, as for a place that is already far
        behind the station.
    """
    raise NotImplementedError


def rate_towards(place: Position, station: StationState) -> RadiansPerSecond:
    """Work out how fast the gimbal has to turn to keep a place in the middle row.

    Args:
        place: On the ground.
        station: At the moment in question.

    Returns:
        The change of `angle_towards`; positive while the station approaches and passes the place.
        It includes the turning of the Earth, which carries the place along.
    """
    raise NotImplementedError


def in_reach(
    place: Position, station: StationState, lowest: Radians, highest: Radians, view: View
) -> bool:
    """Tell whether the cameras could see a place if the gimbal were turned to it.

    Args:
        place: On the ground.
        station: At the moment in question.
        lowest: The smallest gimbal angle that the gimbal may take.
        highest: The largest one to follow to, which is the exit angle.
        view: Decides how far to the side a place may lie.

    Returns:
        True if the angle is allowed, the place is above the horizon and within the image's width.
    """
    raise NotImplementedError
