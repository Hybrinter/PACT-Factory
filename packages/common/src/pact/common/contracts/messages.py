"""What the flight processes tell each other. None of them waits for an answer."""

from dataclasses import dataclass

from pact.common.contracts.commands import (
    CommandReply,
    DiagnosisStep,
    ModeCommand,
    UseConfiguration,
    UseOrbitData,
)
from pact.common.contracts.health import ListedFault, Mode, OtherFault, Problem, Process
from pact.common.contracts.images import ImageRecord
from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class PointingRequest:
    """The observer asks `motion` to turn the cameras. Only the newest request counts.

    Attributes:
        off_nadir_angle: Where to point at `valid_at_uptime`.
        rate: How fast the target moves from there; positive leads towards ram.
        valid_at_uptime: The moment that the angle is meant for.
        expires_at_uptime: When `motion` stops the gimbal unless a newer request has arrived, so
            that a hung observer cannot keep it moving.
    """

    off_nadir_angle: Radians
    rate: RadiansPerSecond
    valid_at_uptime: Seconds
    expires_at_uptime: Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class ModeRequest:
    """The courier passes a ground command for another mode straight to `motion`.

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
    command: UseOrbitData | UseConfiguration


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

    Send it when the fault begins. While it lasts, send it again whenever a `MotionReport` shows a
    newer order: `motion` ignores a notice from before the order that cleared its list.

    Attributes:
        kind: What failed. Only `motion` itself notices the other kinds of fault.
        text: One sentence for the operator.
        last_order: As in the newest `MotionReport` that the sender has read, or nothing.
    """

    kind: OtherFault
    text: str
    last_order: int | None


@dataclass(frozen=True, slots=True, kw_only=True)
class ObserverReady:
    """The observer tells `motion` regularly that it is alive, and with which settings.

    It says nothing about whether the cameras or the model work.

    Attributes:
        settings_digest: That of the settings card in use.
        expires_at_uptime: From when on `motion` takes the observer for silent, unless a newer
            message has come.
    """

    settings_digest: str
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
class MotionReport:
    """What `motion` tells the others many times a second.

    The observer takes images only while these arrive and allow it. Never follow a report that was
    measured before the last one of the same start.

    Attributes:
        start: A random identifier of the start of `motion`. Every order has to name it (SAF-013).
        measured_at_uptime: When the gimbal was read.
        mode: What the payload may do now.
        mode_order: The number of the order that began the mode, or nothing if none did.
        step: What to do in a diagnosis; nothing in the other modes.
        off_nadir_angle: Where the gimbal points, or nothing if it has no reference yet.
        rate: How fast that changes; positive turns towards ram.
        is_stowed: Whether the cameras face ram and have stopped turning.
        is_initialized: Whether an initialization has been completed since the start.
        contact_time_left: How long until the deadman timer runs out; 0 once it has.
        last_order: The highest number of all mode requests so far, or nothing since the start.
        last_reply: The answer to the mode request handled last, or nothing since the start. A
            request up to `last_order` that never gets one was overtaken by the order to enter safe
            mode.
        faults: The list, lowest number first (SAF-016).
        problems: What disturbs the gimbal at the moment, oldest first.
    """

    start: str
    measured_at_uptime: Seconds
    mode: Mode
    mode_order: int | None
    step: DiagnosisStep | None
    off_nadir_angle: Radians | None
    rate: RadiansPerSecond
    is_stowed: bool
    is_initialized: bool
    contact_time_left: Seconds
    last_order: int | None
    last_reply: CommandReply | None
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
