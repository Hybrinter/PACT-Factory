"""Every order that the ground can give, and the payload's answer to it."""

from dataclasses import dataclass
from enum import StrEnum

from pact.common.contracts.orbit import AttitudePlan, OrbitData
from pact.common.contracts.units import Radians


@dataclass(frozen=True, slots=True, kw_only=True)
class Knowledge:
    """Proves that the sender of an order knew the situation on board (SAF-013).

    Attributes:
        start: The identifier of the start of `motion`, as last reported.
        fault_number: The highest that the ground has seen since that start; 0 if there was none.
    """

    start: str
    fault_number: int


@dataclass(frozen=True, slots=True, kw_only=True)
class EnterSafeMode:
    """Stop imaging and all movement at once, wherever the cameras point. This always works."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Initialize:
    """Check the whole payload, and search for the gimbal's position if it is not known (SAF-018).

    Attributes:
        known: What the ground knew.
    """

    known: Knowledge


@dataclass(frozen=True, slots=True, kw_only=True)
class EnterStandby:
    """Keep still, so that the settings can be changed (SAF-015).

    Attributes:
        known: What the ground knew.
    """

    known: Knowledge


@dataclass(frozen=True, slots=True, kw_only=True)
class Stow:
    """Stop imaging, turn the cameras to face forward and keep them there (SAF-003).

    It overrules tracking (SAF-005) and needs no initialization. Given again during a stow, it
    begins that stow anew.

    Attributes:
        known: What the ground knew. Only dangers and faults of the gimbal matter.
    """

    known: Knowledge


@dataclass(frozen=True, slots=True, kw_only=True)
class Observe:
    """Look for plumes and follow them. Nothing on board does this by itself.

    Attributes:
        known: What the ground knew.
        settings_digest: That of the settings card with which to observe (DAT-009). Any other set
            on board leads to a refusal.
    """

    known: Knowledge
    settings_digest: str


@dataclass(frozen=True, slots=True, kw_only=True)
class SlowMove:
    """Turn the cameras slowly to one angle.

    Attributes:
        gimbal_angle: Has to be within the range of the gimbal.
    """

    gimbal_angle: Radians


@dataclass(frozen=True, slots=True, kw_only=True)
class FindReference:
    """Search for the reference mark once. Refused if the position is known already."""


@dataclass(frozen=True, slots=True, kw_only=True)
class TakeRawImages:
    """Take a few matched pairs and store them, without the model.

    Attributes:
        count: At least 1.
    """

    count: int


type DiagnosisStep = SlowMove | FindReference | TakeRawImages


@dataclass(frozen=True, slots=True, kw_only=True)
class Diagnose:
    """Do one small thing, and then return to safe mode (SAF-019).

    Attributes:
        known: What the ground knew.
        step: What to do.
    """

    known: Knowledge
    step: DiagnosisStep


type ModeCommand = EnterSafeMode | Initialize | EnterStandby | Stow | Observe | Diagnose


@dataclass(frozen=True, slots=True, kw_only=True)
class UseOrbitData:
    """Predict the station's path from newer elements.

    Attributes:
        orbit: Replaces what was used so far. Refused if its epoch is older.
    """

    orbit: OrbitData


@dataclass(frozen=True, slots=True, kw_only=True)
class UseAttitude:
    """Take the station's attitude from a newer plan (TRK-018).

    Attributes:
        plan: Replaces what was used so far. Refused if it was made earlier.
    """

    plan: AttitudePlan


@dataclass(frozen=True, slots=True, kw_only=True)
class UseFlightSettings:
    """Replace all settings at once, with the model and calibration, and keep them after a restart.

    The files that they name must have been uploaded before. A model that proves too weak on board
    is refused together with its settings, and the former set stays (DAT-009).

    Attributes:
        card: The exact bytes of a settings card, so that its digest is the same on both sides.
    """

    card: bytes


@dataclass(frozen=True, slots=True, kw_only=True)
class SendImages:
    """Downlink certain stored images next, before those that the payload would pick.

    Attributes:
        image_ids: The wanted images, most important first.
    """

    image_ids: tuple[str, ...]


type Command = ModeCommand | UseOrbitData | UseAttitude | UseFlightSettings | SendImages


class Outcome(StrEnum):
    """How a command ended. `REFUSED` changed nothing; `FAILED` may have been carried out partly."""

    DONE = "done"
    REFUSED = "refused"
    FAILED = "failed"


@dataclass(frozen=True, slots=True, kw_only=True)
class CommandReply:
    """What became of one command. Every command gets exactly one.

    Attributes:
        number: That of the ground message which held the command.
        outcome: Whether it was carried out.
        reason: One sentence for the operator; empty if it was carried out.
    """

    number: int
    outcome: Outcome
    reason: str
