"""Keeping plumes in view: what they are aimed at, how images improve that, and where to point."""

from dataclasses import dataclass

from pact.common.contracts.images import PlumeRegion
from pact.common.contracts.messages import PointingRequest
from pact.common.contracts.orbit import Attitude, OrbitData, Position, StationState
from pact.common.contracts.units import Pixels, Radians, Seconds
from pact.flight.tracking.geometry import View
from pact.flight.tracking.residual import Residual


@dataclass(frozen=True, slots=True, kw_only=True)
class ImagePoint:
    """A place in the aligned image.

    Attributes:
        row: Downwards from the upper edge.
        column: To the right from the left edge.
    """

    row: Pixels
    column: Pixels


@dataclass(frozen=True, slots=True, kw_only=True)
class Target:
    """The best knowledge of where the plumes of an encounter are.

    Attributes:
        anchor: Where the first detection placed their middle. It stays the same once confirmed.
        residual: How far their middle is from there, as an angle, at `updated_at`.
        first_seen_at: The exposure of the image that set the anchor.
        updated_at: The exposure of the newest image that corrected the residual.
        last_seen_at: The exposure of the newest image that showed any plume.
        last_agreed_at: The exposure of the newest image that fitted the estimate.
        is_confirmed: Whether a second image has shown a plume near the anchor.
    """

    anchor: Position
    residual: Residual
    first_seen_at: Seconds
    updated_at: Seconds
    last_seen_at: Seconds
    last_agreed_at: Seconds
    is_confirmed: bool


def middle_of(regions: tuple[PlumeRegion, ...]) -> ImagePoint | None:
    """Find the one point that stands for all plumes in an image (TRK-007).

    Everything that follows uses this point, so that no two checks look at different regions.

    Args:
        regions: All that were found in it.

    Returns:
        The mean of their centers, each weighted by the square root of its size. Regions that are
        cut off count only if there is no whole one. Nothing if there are no regions.
    """
    raise NotImplementedError


def choose_target(
    regions: tuple[PlumeRegion, ...],
    station: StationState,
    gimbal_angle: Radians,
    exit_angle: Radians,
    view: View,
) -> Target | None:
    """Start to follow what an image taken in search or rewind mode shows.

    Args:
        regions: All that were found in it.
        station: As predicted for the moment of the exposure.
        gimbal_angle: Of the gimbal at the same moment.
        exit_angle: The gimbal angle where following ends. Plumes that would need this angle or a
            larger one are not chosen, so that an encounter that just ended there cannot start
            again.
        view: Of the image.

    Returns:
        A target that is not confirmed yet, or nothing if there is none that can still be followed.
    """
    raise NotImplementedError


def update_target(
    target: Target,
    regions: tuple[PlumeRegion, ...],
    station: StationState,
    gimbal_angle: Radians,
    view: View,
) -> Target:
    """Improve the target with a new image.

    The angle of the gimbal plus the angle within the image gives the direction of the plumes. How
    the gimbal moved meanwhile cancels out, so it does not matter how late the image arrives.

    Args:
        target: As known before this image.
        regions: All that were found in the image, which is newer than the last one.
        station: As predicted for the moment of the exposure, from the same orbit data as before.
        gimbal_angle: Of the gimbal at the same moment.
        view: Of the image.

    Returns:
        The same target if there are no regions. Until it is confirmed, regions near the anchor
        confirm it if enough time has passed, and others replace the anchor. After that, the
        residual follows the image, but an image that does not fit can pull it only a little, and
        more the longer none has fitted.
    """
    raise NotImplementedError


def point_at(
    target: Target, orbit: OrbitData, attitude: Attitude, utc: Seconds, uptime: Seconds
) -> PointingRequest:
    """Ask for the angle and rate that keep the plumes in the middle of the image.

    This works with or without new images, and is due several times a second.

    Args:
        target: What to follow.
        orbit: Predicts the station's path. It must not change during an encounter.
        attitude: The station's present one.
        utc: The present, for the prediction.
        uptime: The same moment since the computer started, for the request.

    Returns:
        A request for the present that expires soon: the predicted angle plus the offset, and the
        predicted rate plus the drift. Its angle may be outside the gimbal's range, which only
        `motion` enforces.

    Raises:
        ValueError: If the station's path cannot be predicted.
    """
    raise NotImplementedError
