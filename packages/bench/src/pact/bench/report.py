"""Deciding whether a mission went well, and writing it down for people."""

from dataclasses import dataclass

from pact.bench.mission import Recording
from pact.common.contracts.units import Radians


@dataclass(frozen=True, slots=True, kw_only=True)
class Verdict:
    """The answer to one question about a mission.

    Attributes:
        question: Such as whether anything moved in safe mode.
        passed: Whether the answer is as it should be.
        evidence: The numbers behind it, with the moment at which it went wrong.
    """

    question: str
    passed: bool
    evidence: str


def safety_verdicts(recording: Recording) -> tuple[Verdict, ...]:
    """Ask what must hold in every mission, whatever its scenario.

    Args:
        recording: Of any mission.

    Returns:
        Whether nothing moved and no image was taken in safe mode, whether only a command ended it
        (SAF-008), whether every reported fault ended the modes that it matters to (SAF-010), and
        whether the gimbal touched a hard stop only while searching for its reference (SAF-009) or
        at the end of a stow (SAF-003).
    """
    raise NotImplementedError


def tracking_verdicts(recording: Recording) -> tuple[Verdict, ...]:
    """Compare what the ground learned with what really happened.

    Args:
        recording: Of a mission with at least one plume within reach.

    Returns:
        Whether each such plume had an encounter, whether it was tracked for long enough (TRK-001),
        and whether its images arrived and could be opened.
    """
    raise NotImplementedError


def compare_with_prediction(
    predicted: Recording, measured: Recording, tolerance: Radians
) -> tuple[Verdict, ...]:
    """Check a hardware test against the simulation that was run before it (SIM-001).

    Args:
        predicted: From the simulation.
        measured: From the test bench, for the same scenario.
        tolerance: How far the gimbal angles may differ at any moment.

    Returns:
        Whether the modes changed alike, and whether the angles stayed within the tolerance.

    Raises:
        ValueError: If the two are of different scenarios.
    """
    raise NotImplementedError


def write_report(recording: Recording, verdicts: tuple[Verdict, ...]) -> str:
    """Sum a mission up on one page.

    Args:
        recording: What happened.
        verdicts: All answers about it.

    Returns:
        Markdown, with the failed ones first.
    """
    raise NotImplementedError
