"""Judging the mission by how long it kept plumes in view (TRK-001)."""

from dataclasses import dataclass

from pact.common.contracts.messages import EncounterReport
from pact.common.contracts.units import Unitless


@dataclass(frozen=True, slots=True, kw_only=True)
class MissionResult:
    """How far the mission has come.

    Attributes:
        encounters: How many there were. Each counts by itself, however long it was (TRK-005).
        share_in_view: The time with a plume in view in all encounters together, divided by the time
            that one could have been seen; 0 without encounters.
        successful: Whether that share is at least the one needed.
    """

    encounters: int
    share_in_view: Unitless
    successful: bool


def judge_mission(reports: tuple[EncounterReport, ...], share_needed: Unitless) -> MissionResult:
    """Apply the criterion to everything reported so far.

    Args:
        reports: In any order. A repeated one counts once.
        share_needed: The `share_in_view` of the ground settings.

    Returns:
        The result up to now, which later encounters can still make better or worse.
    """
    raise NotImplementedError
