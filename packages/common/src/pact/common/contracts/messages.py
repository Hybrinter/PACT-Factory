"""What the flight processes tell each other. None of them waits for an answer."""

from dataclasses import dataclass

from pact.common.contracts.commands import (
    UseCalibration,
    UseConfiguration,
    UseModel,
    UseOrbitData,
)
from pact.common.contracts.health import Mode, Problem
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
        mode: What the ground wants.
        number: That of the ground message, for the reply.
    """

    mode: Mode
    number: int


@dataclass(frozen=True, slots=True, kw_only=True)
class ObserverCommand:
    """The courier passes on a ground command that concerns the observer.

    The observer answers with a `CommandReply` once the change is made or has failed.

    Attributes:
        number: That of the ground message, for the reply.
        command: What to use from now on.
    """

    number: int
    command: UseOrbitData | UseConfiguration | UseModel | UseCalibration


@dataclass(frozen=True, slots=True, kw_only=True)
class GroundContact:
    """The courier tells `motion` that a valid ground message came, which resets the deadman timer.

    Attributes:
        received_at_uptime: When it came. Any kind of message counts (SAF-007).
    """

    received_at_uptime: Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class FaultNotice:
    """The observer or the courier tells `motion` of a fault, which leads to safe mode (SAF-010).

    Attributes:
        fault: What went wrong. A disturbance does not belong here.
    """

    fault: Problem


@dataclass(frozen=True, slots=True, kw_only=True)
class MotionReport:
    """What `motion` tells the others many times a second.

    The observer takes images only while these arrive and say `OBSERVING`.

    Attributes:
        measured_at_uptime: When the gimbal was read.
        mode: What the payload may do now.
        off_nadir_angle: Where the gimbal points, or nothing if it has no reference yet.
        rate: How fast that changes; positive turns towards ram.
        contact_time_left: How long until the deadman timer runs out; 0 once it has.
        last_request: The number of the last mode request handled, or nothing since the start.
        refusal: Why that request was refused; empty if it was not.
        problems: What is wrong with the gimbal at the moment, oldest first.
    """

    measured_at_uptime: Seconds
    mode: Mode
    off_nadir_angle: Radians | None
    rate: RadiansPerSecond
    contact_time_left: Seconds
    last_request: int | None
    refusal: str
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
