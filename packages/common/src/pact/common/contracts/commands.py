"""Every order that the ground can give, and the payload's answer to it."""

from dataclasses import dataclass
from enum import StrEnum

from pact.common.contracts.configuration import Configuration
from pact.common.contracts.orbit import OrbitData


@dataclass(frozen=True, slots=True, kw_only=True)
class Observe:
    """Leave safe mode or stow, and look for plumes. Nothing on board does this by itself."""


@dataclass(frozen=True, slots=True, kw_only=True)
class Stow:
    """Stop imaging, turn the cameras to face ram and keep them there (SAF-003).

    It overrules tracking (SAF-005) and leads straight from safe mode to stow, without observing
    in between (SAF-008).
    """


@dataclass(frozen=True, slots=True, kw_only=True)
class EnterSafeMode:
    """Stop imaging and all movement at once, wherever the cameras point."""


@dataclass(frozen=True, slots=True, kw_only=True)
class UseOrbitData:
    """Predict the station's path from newer elements.

    Attributes:
        orbit: Replaces what was used so far. Refused if its epoch is older.
    """

    orbit: OrbitData


@dataclass(frozen=True, slots=True, kw_only=True)
class UseConfiguration:
    """Replace all settings at once, with the model and calibration, and keep them after a restart.

    The files that they name must have been uploaded before. A model that proves too weak on board
    is refused together with its settings, and the former set stays (DAT-009).

    Attributes:
        configuration: The complete new set.
    """

    configuration: Configuration


@dataclass(frozen=True, slots=True, kw_only=True)
class SendImages:
    """Downlink certain stored images next, before those that the payload would pick.

    Attributes:
        image_ids: The wanted images, most important first.
    """

    image_ids: tuple[str, ...]


type Command = Observe | Stow | EnterSafeMode | UseOrbitData | UseConfiguration | SendImages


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
