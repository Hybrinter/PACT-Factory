"""Things that go wrong during a simulated mission, at a time set in advance.

The bench causes failures. Whether one is a fault or a disturbance is for the payload to decide
(SAF-010, SAF-011), and for `report` to check.
"""

from dataclasses import dataclass
from enum import StrEnum

from pact.common.contracts.units import Seconds


class FailureKind(StrEnum):
    """What can be made to fail.

    `POWER_CUT` stops all of the payload, and its end is a restart. A frozen or crashed process
    stops alone. `MOTOR_OFF` is the gimbal's controller protecting its motor. The others make a
    device answer with `DeviceError`, or the link go silent.
    """

    POWER_CUT = "power_cut"
    OBSERVER_FROZEN = "observer_frozen"
    OBSERVER_CRASHED = "observer_crashed"
    COURIER_CRASHED = "courier_crashed"
    MOTION_CRASHED = "motion_crashed"
    CAMERAS_FAIL = "cameras_fail"
    MOTOR_OFF = "motor_off"
    GIMBAL_FAILS = "gimbal_fails"
    DRIVE_FAILS = "drive_fails"
    LINK_DOWN = "link_down"


@dataclass(frozen=True, slots=True, kw_only=True)
class Failure:
    """One planned failure.

    Attributes:
        kind: What fails.
        starts_after: Counted from the start of the mission.
        duration: How long it lasts. A crashed process is started again at the end.
    """

    kind: FailureKind
    starts_after: Seconds
    duration: Seconds


def active_failures(failures: tuple[Failure, ...], elapsed: Seconds) -> frozenset[FailureKind]:
    """Find out what is broken at a given moment.

    Args:
        failures: All that are planned; they may overlap.
        elapsed: Since the start of the mission.

    Returns:
        The kinds that have started and are not over yet.
    """
    raise NotImplementedError
