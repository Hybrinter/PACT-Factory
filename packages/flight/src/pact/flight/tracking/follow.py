"""Keeping one plume in view: where it is, whether an image shows it again, and where to point."""

from dataclasses import dataclass

from pact.common.contracts.images import Plume
from pact.common.contracts.messages import PointingRequest
from pact.common.contracts.orbit import Attitude, OrbitData, Position, StationState
from pact.common.contracts.units import Meters, Radians, Seconds
from pact.flight.tracking.geometry import View


@dataclass(frozen=True, slots=True, kw_only=True)
class Target:
    """The best knowledge of where the followed plume is.

    Attributes:
        place: Its center on the ground, averaged over all sightings.
        uncertainty: How far it may be from there; shrinks with each sighting and grows between.
        last_seen_at: The exposure of the newest image that showed it.
    """

    place: Position
    uncertainty: Meters
    last_seen_at: Seconds


def choose_target(
    plumes: tuple[Plume, ...],
    station: StationState,
    off_nadir_angle: Radians,
    exit_angle: Radians,
    view: View,
) -> Target | None:
    """Pick the plume to follow from an image taken in search or rewind mode.

    How to choose between several plumes is still to be defined by the owner.

    Args:
        plumes: All that were found in it.
        station: At the moment of the exposure.
        off_nadir_angle: Of the gimbal at the same moment.
        exit_angle: Where following ends. A plume that has come this near to nadir is not chosen, so
            that an encounter that just ended there cannot start again.
        view: Of the image.

    Returns:
        A plume that can still be followed, or nothing if there is none.
    """
    raise NotImplementedError


def update_target(
    target: Target,
    plumes: tuple[Plume, ...],
    station: StationState,
    off_nadir_angle: Radians,
    view: View,
) -> Target:
    """Look for the followed plume in a new image and improve its place.

    Args:
        target: As known before this image.
        plumes: All that were found in the image.
        station: At the moment of the exposure.
        off_nadir_angle: Of the gimbal at the same moment.
        view: Of the image.

    Returns:
        A better estimate if one of the plumes is near enough to be the same. Otherwise only the
        uncertainty has grown.
    """
    raise NotImplementedError


def point_at(
    target: Target, orbit: OrbitData, attitude: Attitude, utc: Seconds, uptime: Seconds
) -> PointingRequest:
    """Ask for the angle and rate that keep the plume in the middle of the image.

    Args:
        target: The plume to follow.
        orbit: Predicts the station's path.
        attitude: The station's present one.
        utc: The present, for the prediction.
        uptime: The same moment since the computer started, for the request.

    Returns:
        A request for the present that expires soon. Its angle may be outside the gimbal's range,
        which only `motion` enforces.

    Raises:
        ValueError: If the station's path cannot be predicted.
    """
    raise NotImplementedError
