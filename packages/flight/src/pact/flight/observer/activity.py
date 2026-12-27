"""What the observer is busy with while the mode allows it to observe."""

from enum import StrEnum

from pact.common.contracts.health import Mode
from pact.common.contracts.messages import MotionReport
from pact.common.contracts.units import Radians, Seconds


class Activity(StrEnum):
    """The stages of observing.

    `RESTING` takes no images, `SEARCHING` waits for a plume at the search angle, `FOLLOWING` is an
    encounter, and `REWINDING` returns to the search angle.
    """

    RESTING = "resting"
    SEARCHING = "searching"
    FOLLOWING = "following"
    REWINDING = "rewinding"


def permitted_mode(report: MotionReport | None, uptime: Seconds) -> Mode:
    """Read the mode from what `motion` last said.

    Args:
        report: The newest one, or nothing if none has come since the start.
        uptime: The present, since the computer started.

    Returns:
        The reported mode, or `SAFE` if the report is missing or too old to rely on.
    """
    raise NotImplementedError


def next_activity(
    activity: Activity,
    mode: Mode,
    off_nadir_angle: Radians | None,
    search_angle: Radians,
    *,
    has_target: bool,
) -> Activity:
    """Move from one stage to the next.

    Args:
        activity: The present stage.
        mode: From `permitted_mode`.
        off_nadir_angle: Where the gimbal points, or nothing if that is not known.
        search_angle: Where it should point to search.
        has_target: Whether there is a plume to follow and its encounter is not over. A plume that
            is found during a rewind does not count (TRK-005).

    Returns:
        `RESTING` in every mode except `OBSERVING`. Otherwise `FOLLOWING` while there is a target,
        `REWINDING` from its end until the gimbal is back at the search angle, and then `SEARCHING`.
    """
    raise NotImplementedError
