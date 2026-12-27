"""The state that the payload is in, as each process sees it and as the ground hears of it."""

from dataclasses import dataclass
from enum import StrEnum

from pact.common.contracts.units import Celsius, Radians, Seconds


class Mode(StrEnum):
    """What the payload may do. Only `motion` changes it; the others follow its reports.

    `SAFE` is safe mode, `STOWED` keeps the cameras facing ram without imaging, and `OBSERVING`
    looks for plumes and follows them. Every fault leads to `SAFE` (SAF-010), and only a command
    from the ground ends it (SAF-008).
    """

    SAFE = "safe"
    STOWED = "stowed"
    OBSERVING = "observing"


class Process(StrEnum):
    """The programs that make up the flight software."""

    OBSERVER = "observer"
    MOTION = "motion"
    COURIER = "courier"


@dataclass(frozen=True, slots=True, kw_only=True)
class Problem:
    """Something that went wrong on board and that the ground should know.

    Attributes:
        process: The program that noticed it.
        noticed_at: When it noticed this first.
        text: One sentence for the operator.
        is_fault: Whether it is a fault, which leads to safe mode (SAF-010), or only a disturbance,
            which the payload handles by itself (SAF-011).
    """

    process: Process
    noticed_at: Seconds
    text: str
    is_fault: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class ObserverHealth:
    """What the observer tells the courier regularly. Silence means that it hangs.

    Attributes:
        sent_at: When it wrote this.
        visible_temperature: The color camera, or nothing while it is off.
        swir_temperature: The infrared camera, or nothing while it is off.
        model_name: The model in use, or nothing if none could be loaded.
        configuration_name: The settings in use.
        orbit_epoch_at: The epoch of the orbit data in use, or nothing if there is none.
        problems: What is wrong at the moment, oldest first.
    """

    sent_at: Seconds
    visible_temperature: Celsius | None
    swir_temperature: Celsius | None
    model_name: str | None
    configuration_name: str
    orbit_epoch_at: Seconds | None
    problems: tuple[Problem, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class HealthReport:
    """What the courier sends to the ground regularly, whatever the mode.

    Attributes:
        sent_at: When the courier wrote this.
        started_at: When the payload last started, which shows a restart.
        mode: As `motion` last reported it, or nothing if `motion` is silent.
        off_nadir_angle: Where the gimbal points, or nothing if that is not known.
        contact_time_left: How long until the deadman timer runs out, or nothing if `motion` is
            silent.
        observer: The observer's last word, or nothing if it is silent.
        computer_temperature: The hottest part of the Jetson.
        free_bytes: Space left on the imagery drive, with the reserved part included.
        problems: What the courier and `motion` found wrong, oldest first.
    """

    sent_at: Seconds
    started_at: Seconds
    mode: Mode | None
    off_nadir_angle: Radians | None
    contact_time_left: Seconds | None
    observer: ObserverHealth | None
    computer_temperature: Celsius
    free_bytes: int
    problems: tuple[Problem, ...]
