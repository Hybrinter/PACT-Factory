"""The Xeryon stage and its controller (HAR-001).

According to Xeryon's manual (XD-C, version 3.1), after power returns the encoder only counts from
where it is, until it passes the one mark on each turn. The controller's own index search turns
around by running into something, so it is not used here. No timeout for a silent computer is
documented, only `TOU2`, which limits how long the motor may stay on.
"""

from typing import override

from pact.common.contracts.devices import Gimbal
from pact.common.contracts.units import Radians, RadiansPerSecond


class XeryonGimbal(Gimbal):
    """The stage behind its serial connection. It translates off-nadir angles to encoder counts."""

    def __init__(self, port: str, nadir_offset: Radians) -> None:
        """Open the connection without causing any movement, and set the motor's time limit.

        Never reset the controller here, as Xeryon's own library does: that may lose the reference,
        which could otherwise outlast a restart of this process.

        Args:
            port: The name of the serial port.
            nadir_offset: What the encoder reads when the cameras look straight down.

        Raises:
            DeviceError: If the controller does not answer.
        """
        raise NotImplementedError

    @override
    def angle(self) -> Radians | None:
        raise NotImplementedError

    @override
    def find_reference(self, rate: RadiansPerSecond) -> None:
        raise NotImplementedError

    @override
    def move(self, off_nadir_angle: Radians, rate: RadiansPerSecond) -> None:
        raise NotImplementedError

    @override
    def stop(self) -> None:
        raise NotImplementedError
