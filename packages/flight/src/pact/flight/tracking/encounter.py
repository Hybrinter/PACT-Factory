"""Keeping the record of one encounter, on which the success criteria are judged (TRK-001)."""

from dataclasses import dataclass

from pact.common.contracts.messages import EncounterReport
from pact.common.contracts.units import Seconds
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
    encounter: Encounter, moment: Seconds, longest_gap: Seconds, *, reachable: bool
) -> bool:
    """Decide when to give up on the plume and rewind.

    Args:
        encounter: Up to date.
        moment: The present, in UTC.
        longest_gap: How long the plume may stay undetected.
        reachable: Whether the gimbal can still show the plume, from `in_reach`.

    Returns:
        True once the plume is out of reach or was not seen for longer than `longest_gap`.
    """
    raise NotImplementedError


def report_encounter(encounter: Encounter, ended_at: Seconds) -> EncounterReport:
    """Sum up a finished encounter for the ground.

    Args:
        encounter: Up to date.
        ended_at: The start of the rewind.

    Returns:
        The same times, now final.
    """
    raise NotImplementedError
