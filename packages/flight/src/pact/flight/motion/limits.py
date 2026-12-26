"""How far and how fast the gimbal may turn. No command and no setting can change this."""

from dataclasses import dataclass

from pact.common.contracts.messages import PointingRequest
from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class Limits:
    """The range that the hardware can take without harm.

    Attributes:
        lowest: The smallest off-nadir angle.
        highest: The largest one, which is that of a stow (SAF-003).
        highest_rate: In both directions.
        braking_time: The longest that a stop takes from `highest_rate`.
        search_rate: For finding the reference; positive turns towards ram. Slow enough to do no
            harm at the end of the range, whose place is unknown during the search.
        longest_search: How long that may take before it counts as failed.
    """

    lowest: Radians
    highest: Radians
    highest_rate: RadiansPerSecond
    braking_time: Seconds
    search_rate: RadiansPerSecond
    longest_search: Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class Move:
    """A movement that has been found safe.

    Attributes:
        off_nadir_angle: Where it ends.
        rate: The highest speed on the way; always positive.
    """

    off_nadir_angle: Radians
    rate: RadiansPerSecond


def flight_limits() -> Limits:
    """Give the limits of the real gimbal. They still have to be measured.

    Returns:
        The same values every time.
    """
    raise NotImplementedError


def limit_request(
    request: PointingRequest, angle: Radians, uptime: Seconds, limits: Limits
) -> Move | None:
    """Turn what the observer wants into a movement that is safe.

    Args:
        request: The newest one, with any angle and rate.
        angle: Where the gimbal is now, off nadir.
        uptime: The present, since the computer started.
        limits: Those of the gimbal.

    Returns:
        A movement that ends within the range, slow enough to stop there; or nothing if the request
        has expired.
    """
    raise NotImplementedError
