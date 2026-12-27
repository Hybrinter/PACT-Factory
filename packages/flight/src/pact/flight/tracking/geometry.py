"""Lines of sight: from a pixel to a place on the ground, and from a place to a gimbal angle.

The gimbal turns about one axis only, so it can follow a place along the track but not sideways.
"""

from dataclasses import dataclass

from pact.common.contracts.orbit import Position, StationState
from pact.common.contracts.units import Pixels, Radians, RadiansPerSecond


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


def place_in_image(
    row: Pixels, column: Pixels, station: StationState, off_nadir_angle: Radians, view: View
) -> Position | None:
    """Find what a pixel shows, assuming that it lies at sea level.

    Args:
        row: Downwards from the upper edge.
        column: To the right from the left edge.
        station: At the moment of the exposure.
        off_nadir_angle: Of the gimbal at the same moment.
        view: Of the image in question.

    Returns:
        Where the line of sight first meets the ground, or nothing if it passes the Earth by.
    """
    raise NotImplementedError


def angle_towards(place: Position, station: StationState) -> Radians:
    """Work out how the gimbal has to turn to bring a place to the middle row.

    Args:
        place: On the ground.
        station: At the moment in question.

    Returns:
        The off-nadir angle. It can lie outside the gimbal's range, and is negative for a place
        that is already behind the station.
    """
    raise NotImplementedError


def rate_towards(place: Position, station: StationState) -> RadiansPerSecond:
    """Work out how fast the gimbal has to turn to keep a place in the middle row.

    Args:
        place: On the ground.
        station: At the moment in question.

    Returns:
        The change of `angle_towards`; negative while the station approaches and passes the place.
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
        lowest: The smallest off-nadir angle to follow to, which is the exit angle.
        highest: The largest one that the gimbal may take.
        view: Decides how far to the side a place may lie.

    Returns:
        True if the angle is allowed, the place is above the horizon and within the image's width.
    """
    raise NotImplementedError
