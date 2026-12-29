"""The program that runs the courier: the link, uploads, downlink and the imagery drive."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from pact.common.contracts.commands import CommandReply
from pact.common.contracts.devices import Clock, Link, Storage
from pact.common.contracts.health import ObserverHealth
from pact.common.contracts.health_report import HealthReport
from pact.common.contracts.messages import (
    EncounterReport,
    FaultNotice,
    GroundContact,
    ImageSaved,
    LastAngle,
    ModeRequest,
    MotionReport,
    ObserverCommand,
    SettingsTried,
    TrySettings,
    UseSettings,
)
from pact.common.contracts.units import Celsius, Unitless

type CourierMessage = (
    ModeRequest
    | GroundContact
    | FaultNotice
    | ObserverCommand
    | TrySettings
    | UseSettings
    | LastAngle
)
type News = (
    MotionReport | ImageSaved | EncounterReport | ObserverHealth | CommandReply | SettingsTried
)


@dataclass(frozen=True, slots=True, kw_only=True)
class CourierDevices:
    """All that the courier uses from outside.

    Attributes:
        link: To the ground. Nobody else may use it.
        clock: Real or simulated.
        images: The imagery drive. Only the courier deletes from it.
        uploads: Where files from the ground are kept, on the drive of the operating system.
        computer_temperature: Measures the hottest part of the Jetson.
        draw: Gives a random number from 0 to below 1.
    """

    link: Link
    clock: Clock
    images: Storage
    uploads: Storage
    computer_temperature: Callable[[], Celsius]
    draw: Callable[[], Unitless]


class CourierLoop:
    """Holds all transfers and the list of images between steps."""

    def __init__(self, devices: CourierDevices) -> None:
        """Pick up where the last run ended, from what is on the drives.

        Args:
            devices: Real or simulated.

        Raises:
            DeviceError: If a drive cannot be read.
        """
        raise NotImplementedError

    def report_health(self) -> HealthReport:
        """Sum up the state of the whole payload for the ground.

        Returns:
            The newest known values. What comes from a process that is silent is left empty.
        """
        raise NotImplementedError

    def step(self, received: Sequence[News]) -> list[CourierMessage]:
        """Read the link, pass commands on, and send as much as the link takes.

        A mode request goes out in the same step in which it arrives. Only an order to observe with
        other settings than the saved ones is refused here. A new settings card is refused outside
        standby mode and while another one is being tested (DAT-009).

        The last angle that a `MotionReport` gave stays on the drive of the operating system, and
        `motion` gets it as a `LastAngle` after each of its starts (SAF-026).

        Devices that fail become a problem in `HealthReport`, not an error; a fault also becomes a
        `FaultNotice` (SAF-010).

        Args:
            received: The messages since the last step, oldest first.

        Returns:
            Messages for `motion` and the observer, in the order they arrived.
        """
        raise NotImplementedError
