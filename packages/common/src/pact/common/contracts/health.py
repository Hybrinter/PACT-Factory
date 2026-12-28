"""The state that the payload is in, as each process sees it and as the ground hears of it."""

from dataclasses import dataclass
from enum import StrEnum

from pact.common.contracts.units import Celsius, Radians, Seconds


class Mode(StrEnum):
    """What the payload may do. Only `motion` changes it; the others follow its reports.

    `tests/acceptance/proofs/modes.toml` says what follows from every event in every mode. Every
    start leads to `SAFE`, and only an order from the ground leads out of it (SAF-008).

    `INITIALIZATION` checks the payload and finds the gimbal's position (SAF-018). `DIAGNOSIS` does
    one small thing (SAF-019). Both end by themselves in `SAFE`. `STANDBY` is for changes that the
    ground wants (SAF-015). `STOW` turns the cameras to face ram and keeps them there; whether they
    have arrived is in the `MotionReport`. `OBSERVING` looks for plumes and follows them.
    """

    SAFE = "safe"
    INITIALIZATION = "initialization"
    DIAGNOSIS = "diagnosis"
    STANDBY = "standby"
    STOW = "stow"
    OBSERVING = "observing"


class Process(StrEnum):
    """The programs that make up the flight software."""

    OBSERVER = "observer"
    MOTION = "motion"
    COURIER = "courier"


class Danger(StrEnum):
    """Faults after which the payload may be out of control. They end every mode, every time.

    `UNORDERED_MOVEMENT` is a gimbal that turns although nobody ordered it. `NO_CONTACT` is three
    weeks without a message from the ground (SAF-007).
    """

    UNORDERED_MOVEMENT = "unordered_movement"
    NO_CONTACT = "no_contact"


class GimbalFault(StrEnum):
    """Faults without whose repair nothing can turn the cameras, so they also end a stow.

    `MOTOR_OFF` is the controller protecting its motor. `GIMBAL_SILENT` is a gimbal that does not
    answer, or does not take orders. `REFERENCE_NOT_FOUND` is a search that took too long,
    `POSITION_LOST` a gimbal that knew its angle and no longer does, and `NOT_ARRIVED` a movement
    that did not end in time.
    """

    MOTOR_OFF = "motor_off"
    GIMBAL_SILENT = "gimbal_silent"
    REFERENCE_NOT_FOUND = "reference_not_found"
    POSITION_LOST = "position_lost"
    NOT_ARRIVED = "not_arrived"


class OtherFault(StrEnum):
    """Faults that do not keep the cameras from turning, so they never end a stow (SAF-010)."""

    SETTINGS = "settings"
    CALIBRATION = "calibration"
    MODEL = "model"
    CAMERA = "camera"
    ORBIT_DATA = "orbit_data"
    DRIVE = "drive"
    HEAT = "heat"
    OBSERVER_SILENT = "observer_silent"
    COURIER_SILENT = "courier_silent"


type FaultKind = Danger | GimbalFault | OtherFault


@dataclass(frozen=True, slots=True, kw_only=True)
class ListedFault:
    """One kind of fault on the list that `motion` keeps (SAF-016).

    Attributes:
        number: Higher than that of every kind listed before. A danger gets a new one every time.
        kind: On the list only once.
        first_noticed: Since the computer started.
        last_noticed: The same as `first_noticed` until it happens again.
        count: How often it has happened since it was listed.
        text: One sentence for the operator, from the last time.
    """

    number: int
    kind: FaultKind
    first_noticed: Seconds
    last_noticed: Seconds
    count: int
    text: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Problem:
    """A disturbance: it went wrong, but the payload handles it by itself (SAF-011).

    Attributes:
        process: The program that noticed it.
        noticed_at: When it noticed this first.
        text: One sentence for the operator.
    """

    process: Process
    noticed_at: Seconds
    text: str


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
