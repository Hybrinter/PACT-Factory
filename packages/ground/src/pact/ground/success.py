"""Judging the mission by the criteria of the proposal (TRK-001)."""

from dataclasses import dataclass

from pact.common.contracts.messages import EncounterReport

ENCOUNTERS_NEEDED = 10
TRACKED_SHARE = 0.8
WELL_TRACKED_SHARE = 0.8


@dataclass(frozen=True, slots=True, kw_only=True)
class MissionResult:
    """How far the mission has come.

    Attributes:
        encounters: How many there were. All are independent, because a rewind lies between any
            two (TRK-005).
        well_tracked: How many of those kept the plume in view for at least `TRACKED_SHARE` of the
            time that it could be seen.
        successful: Whether there are at least `ENCOUNTERS_NEEDED`, and `WELL_TRACKED_SHARE` of
            them are well tracked.
    """

    encounters: int
    well_tracked: int
    successful: bool


def judge_mission(reports: tuple[EncounterReport, ...]) -> MissionResult:
    """Apply the criteria to everything reported so far.

    Args:
        reports: In any order. A repeated one counts once.

    Returns:
        The result up to now, which later encounters can still make better or worse.
    """
    raise NotImplementedError
