"""The Xeryon stage (HAR-001), through its controller in `drivers.xdc` (HAR-004).

The encoder has one mark on each turn, fixed in the hardware. After the controller gets power, it
only counts from where it is until that mark passes. The controller's own search is used to find
it: that one turns around at a hard stop, and ends by itself if this computer fails (SAF-009).
"""

from typing import override

from pact.common.contracts.devices import Gimbal
from pact.common.contracts.units import Radians, RadiansPerSecond


class XeryonGimbal(Gimbal):
    """The stage behind its serial connection. It translates gimbal angles to encoder counts."""

    def __init__(self, port: str, stow_offset: Radians) -> None:
        """Open the connection without causing any movement, and set the motor's time limit.

        Never reset the controller here, as Xeryon's own library does: that loses the reference,
        which could otherwise outlast a restart of this process.

        Args:
            port: The name of the serial port.
            stow_offset: What the encoder reads at the gimbal angle 0, which is that of a stow.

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
    def move(self, gimbal_angle: Radians, rate: RadiansPerSecond) -> None:
        raise NotImplementedError

    @override
    def stop(self) -> None:
        raise NotImplementedError

    @override
    def fault(self) -> str | None:
        raise NotImplementedError

    @override
    def clear_fault(self) -> None:
        raise NotImplementedError
