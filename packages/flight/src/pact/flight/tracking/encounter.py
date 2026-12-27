"""Keeping the record of one encounter (TRK-005), on which success is judged (TRK-001)."""

from dataclasses import dataclass

from pact.common.contracts.configuration import TrackingSettings
from pact.common.contracts.messages import EncounterReport
from pact.common.contracts.units import Radians, Seconds
from pact.flight.tracking.follow import Target


@dataclass(frozen=True, slots=True, kw_only=True)
class Encounter:
    """An encounter that is still going on.

    Attributes:
        encounter_id: Never used twice in the mission.
        started_at: The first detection.
        updated_at: Up to when the two times below are counted.
        target: The plume being followed.
        time_visible: How long the plume could have been seen so far.
        time_tracked: How long it was in fact kept in view so far.
    """

    encounter_id: str
    started_at: Seconds
    updated_at: Seconds
    target: Target
    time_visible: Seconds
    time_tracked: Seconds


def begin_encounter(encounter_id: str, target: Target) -> Encounter:
    """Start counting from the first detection.

    Args:
        encounter_id: One that no other encounter has had.
        target: From the image that showed the plume first.

    Returns:
        A record with both times at 0.
    """
    raise NotImplementedError


def update_encounter(
    encounter: Encounter, target: Target, moment: Seconds, *, reachable: bool, in_view: bool
) -> Encounter:
    """Count the time since the last update.

    Args:
        encounter: As it was then.
        target: The newest estimate of the plume.
        moment: The present, in UTC.
        reachable: Whether the gimbal could have shown the plume, from `in_reach`.
        in_view: Whether the image did show it. Counts only if `reachable`.

    Returns:
        The record with longer times and the new target.

    Raises:
        ValueError: If `moment` lies before the last update.
    """
    raise NotImplementedError


def is_over(
    encounter: Encounter,
    moment: Seconds,
    off_nadir_angle: Radians,
    settings: TrackingSettings,
) -> bool:
    """Decide when to change from tracking mode to rewind mode (TRK-005).

    Args:
        encounter: Up to date.
        moment: The present, in UTC.
        off_nadir_angle: Where the gimbal points.
        settings: The exit angle, and how long a plume may stay undetected.

    Returns:
        True once the gimbal has reached the exit angle, or if the plume counts as lost.
    """
    raise NotImplementedError


def goes_on(former: Encounter, target: Target, separation: Seconds) -> bool:
    """Tell whether a newly found plume continues the encounter that ended last (TRK-006).

    Args:
        former: As it was when its plume was lost.
        target: From the image that shows a plume again.
        separation: The time out of sight that makes a new encounter.

    Returns:
        True if it is the same plume, within the uncertainty of both places, and it was out of sight
        for less than `separation`. The time in between then counts as visible but not as tracked.
    """
    raise NotImplementedError


def report_encounter(
    encounter: Encounter, ended_at: Seconds, still_visible: Seconds
) -> EncounterReport:
    """Sum up a finished encounter for the ground.

    Args:
        encounter: Up to date.
        ended_at: The start of rewind mode.
        still_visible: How long the plume could have been seen after that, up to the exit angle;
            0 unless it was lost before.

    Returns:
        The final times. `still_visible` adds to the time visible but not to the time tracked, so
        that losing a plume early cannot improve the result.
    """
    raise NotImplementedError
