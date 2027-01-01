"""What the flight processes tell each other. None of them waits for an answer."""

from dataclasses import dataclass

from pact.common.contracts.commands import DiagnosisStep, ModeCommand, UseAttitude, UseOrbitData
from pact.common.contracts.configuration import FlightSettings
from pact.common.contracts.health import ListedFault, Mode, OtherFault, Problem, Process
from pact.common.contracts.images import ImageRecord
from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class PointingRequest:
    """The observer asks `motion` to turn the cameras. Only the newest request counts.

    Attributes:
        gimbal_angle: Where to point at `valid_at_uptime`.
        rate: How fast the target moves from there; positive leads away from the stow.
        valid_at_uptime: The moment that the angle is meant for.
        expires_at_uptime: When `motion` stops the gimbal unless a newer request has arrived, so
            that a hung observer cannot keep it moving.
    """

    gimbal_angle: Radians
    rate: RadiansPerSecond
    valid_at_uptime: Seconds
    expires_at_uptime: Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class ModeRequest:
    """The courier passes a ground command for another mode straight to `motion`.

    `motion` answers each with one `CommandReply`, also if it refuses it.

    Attributes:
        number: That of the ground message. A higher one is a later order.
        command: What the ground wants, and what it knew.
    """

    number: int
    command: ModeCommand


@dataclass(frozen=True, slots=True, kw_only=True)
class ObserverCommand:
    """The courier passes on a ground command that concerns the observer.

    The observer answers with a `CommandReply` once the change is made or has failed.

    Attributes:
        number: That of the ground message, for the reply.
        command: What to use from now on.
    """

    number: int
    command: UseOrbitData | UseAttitude


@dataclass(frozen=True, slots=True, kw_only=True)
class TrySettings:
    """The courier asks the observer to test new settings in standby mode, before it saves them.

    The observer loads the files that they name and tests the model on the examples kept on board.
    The settings in use stay the same meanwhile. An observer that has just started gets this before
    `UseSettings`, so that saved settings that crash it cannot keep better ones out.

    Attributes:
        number: That of the ground message with the settings card.
        configuration: What the card holds.
    """

    number: int
    configuration: FlightSettings


@dataclass(frozen=True, slots=True, kw_only=True)
class SettingsTried:
    """The observer tells the courier how a test of new settings ended.

    The courier saves them only if the standby mode in which the test began still lasts: `start`
    and `mode_order` in the `MotionReport` have to be the same. Then it answers the ground.

    Attributes:
        number: As in the `TrySettings`.
        refusal: Why they cannot be used; empty if they can.
    """

    number: int
    refusal: str


@dataclass(frozen=True, slots=True, kw_only=True)
class UseSettings:
    """The courier hands the saved settings to `motion` and to the observer.

    It sends them again for as long as a process reports another digest or none, in every mode
    except observing. So a process needs no file to start, and `motion` never reads a card itself: a
    stow has to work whatever a card contains.

    Attributes:
        settings_digest: The SHA-256 of the settings card, as 64 hexadecimal digits in lower case.
        configuration: What the card holds.
    """

    settings_digest: str
    configuration: FlightSettings


@dataclass(frozen=True, slots=True, kw_only=True)
class GroundContact:
    """The courier tells `motion` that a valid ground message came, which resets the deadman timer.

    Attributes:
        received_at_uptime: When it came. Any kind of message counts (SAF-007).
    """

    received_at_uptime: Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class FaultNotice:
    """The observer or the courier tells `motion` of a fault, which ends some modes (SAF-010).

    While the fault lasts, send one for each new `MotionReport` whose list lacks this kind. So none
    is missed if a message is lost, `motion` starts again or an order clears the list.

    Attributes:
        kind: What failed. Only `motion` itself notices the other kinds of fault.
        text: One sentence for the operator.
        noticed_at: When the sender last found the fault. An older result does not count, so test
            again before sending a second one.
    """

    kind: OtherFault
    text: str
    noticed_at: Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class ObserverReady:
    """The observer tells `motion` regularly that it is alive, and with which settings.

    It says nothing about whether the cameras or the model work.

    Attributes:
        settings_digest: That of the settings card in use, or nothing if there is none.
        expires_at_uptime: From when on `motion` takes the observer for silent, unless a newer
            message has come.
    """

    settings_digest: str | None
    expires_at_uptime: Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class TaskFinished:
    """The observer or the courier has done its part of an initialization or a diagnosis.

    It sends each `FaultNotice` that came out of it first.

    Attributes:
        process: The sender.
        start: As in the `MotionReport` that announced the task.
        mode_order: The same.
    """

    process: Process
    start: str
    mode_order: int


@dataclass(frozen=True, slots=True, kw_only=True)
class LastAngle:
    """The courier tells `motion` after each start of it where the gimbal last pointed (SAF-026).

    It only chooses which way a search begins, and never counts as a position or as a stow. Without
    this message, `motion` begins as if the gimbal were stowed.

    Attributes:
        gimbal_angle: The newest that the courier saved, perhaps from before a power cut.
    """

    gimbal_angle: Radians


@dataclass(frozen=True, slots=True, kw_only=True)
class MotionReport:
    """What `motion` tells the others many times a second.

    The observer takes images only while these arrive and allow it. Never follow a report that was
    written before the last one that you have read.

    Attributes:
        start: A random identifier of the start of `motion`. Every order has to name it (SAF-013).
        reported_at_uptime: When `motion` wrote this. If this is long ago, `motion` is silent.
        measured_at_uptime: When the gimbal was read; earlier than usual if it does not answer.
        mode: What the payload may do now.
        mode_order: The number of the order that began the mode, or nothing if none did.
        step: What to do in a diagnosis; nothing in the other modes.
        gimbal_angle: Where the gimbal pointed then, or nothing if it had no reference yet.
        rate: How fast that changed; positive turns away from the stow.
        is_stowed: Whether the cameras are at the angle of the stow and have stopped turning. False
            if the gimbal did not answer just now, as nobody can know then.
        is_initialized: Whether an initialization has been completed since the start.
        settings_digest: That of the settings card that `motion` uses, or nothing if it has none.
        contact_time_left: How long until the deadman timer runs out; 0 once it has.
        last_order: The highest number of all mode requests so far, or nothing since the start.
        last_fault: The highest fault number since the start, which an order has to name. It stays
            when the list is cleared; 0 if there was no fault.
        faults: The list, lowest number first (SAF-016).
        problems: What disturbs the gimbal at the moment, oldest first.
    """

    start: str
    reported_at_uptime: Seconds
    measured_at_uptime: Seconds
    mode: Mode
    mode_order: int | None
    step: DiagnosisStep | None
    gimbal_angle: Radians | None
    rate: RadiansPerSecond
    is_stowed: bool
    is_initialized: bool
    settings_digest: str | None
    contact_time_left: Seconds
    last_order: int | None
    last_fault: int
    faults: tuple[ListedFault, ...]
    problems: tuple[Problem, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class ImageSaved:
    """The observer hands a finished image to the courier, which alone may delete or send it.

    Attributes:
        record: What is known about it.
        file_name: Where it lies on the imagery drive, compressed without loss.
    """

    record: ImageRecord
    file_name: str


@dataclass(frozen=True, slots=True, kw_only=True)
class EncounterReport:
    """How well the payload kept plumes in view. Success is judged by this (TRK-001).

    Attributes:
        encounter_id: Never used twice in the mission.
        started_at: The first detection.
        ended_at: The start of rewind mode.
        time_visible: How long at least one of its plumes could have been seen, from the first
            detection to the exit angle, computed from their place. It goes on counting after they
            were lost.
        time_tracked: How long at least one was in fact kept in view; at most `time_visible`.
    """

    encounter_id: str
    started_at: Seconds
    ended_at: Seconds
    time_visible: Seconds
    time_tracked: Seconds
