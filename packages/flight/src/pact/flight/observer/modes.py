"""What the observer does while the payload's mode, which only `motion` decides, lets it observe."""

from enum import StrEnum

from pact.common.contracts.health import Mode
from pact.common.contracts.messages import MotionReport
from pact.common.contracts.units import Radians, Seconds


class ObserverMode(StrEnum):
    """What the observer is doing.

    `RESTING` takes no images. `SEARCH` waits for a plume at the entry angle, `TRACKING` follows one
    during an encounter, and `REWIND` returns to the entry angle while still looking for plumes.
    """

    RESTING = "resting"
    SEARCH = "search"
    TRACKING = "tracking"
    REWIND = "rewind"


def permitted_mode(report: MotionReport | None, uptime: Seconds) -> Mode:
    """Read the mode from what `motion` last said.

    Args:
        report: The newest one, or nothing if none has come since the start.
        uptime: The present, since the computer started.

    Returns:
        The reported mode, or `SAFE` if the report is missing or too old to rely on.
    """
    raise NotImplementedError


def next_observer_mode(
    present: ObserverMode,
    permitted: Mode,
    gimbal_angle: Radians | None,
    waiting_angle: Radians,
    *,
    has_target: bool,
) -> ObserverMode:
    """Switch between search, tracking and rewind mode (TRK-005).

    Args:
        present: What the observer is doing now.
        permitted: From `permitted_mode`.
        gimbal_angle: Where the gimbal points, or nothing if that is not known.
        waiting_angle: The gimbal angle that shows the entry angle now, from `gimbal_angle_at`. It
            moves with the attitude of the station, and search mode goes with it.
        has_target: Whether there is a plume to follow and its encounter is not over.

    Returns:
        `RESTING` in every payload mode except `OBSERVING`. Otherwise `TRACKING` whenever there is a
        target, even in the middle of a rewind; without one, `REWIND` until the gimbal is at the
        entry angle, and then `SEARCH`.
    """
    raise NotImplementedError
