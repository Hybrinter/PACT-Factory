"""What the flight software expects of its devices, real ones and simulated ones alike."""

from typing import Protocol

from pact.common.contracts.configuration import Exposure
from pact.common.contracts.images import Band, MatchedPair
from pact.common.contracts.units import Celsius, Radians, RadiansPerSecond, Seconds


class DeviceError(Exception):
    """A device did not answer, or reported that it could not do what was asked."""


class Clock(Protocol):
    """The only source of time. Everything else is handed the time, or this."""

    def utc(self) -> Seconds:
        """Read the date and time. Corrections may make it jump, even backwards.

        Returns:
            Seconds since 1970-01-01 00:00 UTC, without leap seconds.
        """

    def uptime(self) -> Seconds:
        """Read a clock that never jumps, for deadlines and for measuring how long something takes.

        Returns:
            Seconds since the computer started, alike in every process on it.
        """


class Cameras(Protocol):
    """Both cameras together, because their frames must be exposed at the same moment."""

    def switch_on(self) -> None:
        """Prepare for taking images, which also starts to warm the cameras up.

        Raises:
            DeviceError: If either camera does not answer.
        """

    def switch_off(self) -> None:
        """End imaging and let the cameras cool. Harmless if they are off already.

        Raises:
            DeviceError: If either camera does not answer.
        """

    def take_pair(self, visible: Exposure, swir: Exposure) -> MatchedPair:
        """Expose both sensors, with the middles of the exposures at the same moment.

        Args:
            visible: For the color camera.
            swir: For the short-wave infrared camera.

        Returns:
            Both frames, unprocessed.

        Raises:
            DeviceError: If the cameras are off, or either frame is missing or incomplete.
        """

    def temperature(self, band: Band) -> Celsius | None:
        """Ask a camera how warm it is.

        Args:
            band: Which of the two.

        Returns:
            The sensor's reading, or nothing while the camera is off.

        Raises:
            DeviceError: If the camera is on but does not answer.
        """


class Gimbal(Protocol):
    """The one-axis stage that turns the cameras. Only `motion` may hold one."""

    def angle(self) -> Radians | None:
        """Read the encoder.

        Returns:
            The off-nadir angle, or nothing if no reference has been found since power came on.

        Raises:
            DeviceError: If the controller does not answer.
        """

    def find_reference(self, rate: RadiansPerSecond) -> None:
        """Start turning until the encoder passes its reference mark, without waiting for it.

        This moves the cameras. Once the mark has passed, `angle` gives a value and the gimbal
        stops. Until then nothing knows where the range ends: the gimbal may push against a hard
        stop, and then turns the other way. The caller must limit the time.

        Args:
            rate: How fast to turn, and which way first; positive turns towards ram.

        Raises:
            DeviceError: If there is a fault, or the controller does not answer.
        """

    def move(self, off_nadir_angle: Radians, rate: RadiansPerSecond) -> None:
        """Start turning, without waiting for the end. It replaces any earlier target.

        The caller is responsible for the limits.

        Args:
            off_nadir_angle: Where to stop.
            rate: The highest speed on the way; always positive.

        Raises:
            DeviceError: If there is no reference yet, there is a fault, or the controller does not
                answer.
        """

    def stop(self) -> None:
        """Brake at once and hold the angle. Works without a reference.

        Raises:
            DeviceError: If the controller does not answer.
        """

    def fault(self) -> str | None:
        """Ask whether the controller has switched its motor off to protect it (SAF-010).

        Returns:
            One sentence for the operator, or nothing if all is well.

        Raises:
            DeviceError: If the controller does not answer.
        """

    def clear_fault(self) -> None:
        """Let the motor run again. Only a command from the ground may lead to this.

        It moves nothing and forgets any former target. If the cause is still there, the fault
        returns.

        Raises:
            DeviceError: If the controller does not answer.
        """


class Storage(Protocol):
    """A drive that holds named files, with no folders."""

    def names(self) -> tuple[str, ...]:
        """List what is stored.

        Returns:
            Every complete file, in alphabetical order.

        Raises:
            DeviceError: If the drive cannot be read.
        """

    def read(self, name: str) -> bytes:
        """Load one file into memory.

        Args:
            name: As given when it was written.

        Returns:
            The whole content.

        Raises:
            FileNotFoundError: If there is no such file.
            DeviceError: If the drive cannot be read.
        """

    def write(self, name: str, data: bytes) -> None:
        """Save a file so that a power cut leaves either all of it or the former state.

        Once this returns, the file outlasts a power cut. The other side may delete its original
        because of that (DAT-002).

        Args:
            name: Replaces a file that already has it.
            data: The whole content.

        Raises:
            DeviceError: If the drive is full or cannot be written.
        """

    def delete(self, name: str) -> None:
        """Remove a file for good.

        Args:
            name: As given when it was written.

        Raises:
            FileNotFoundError: If there is no such file.
            DeviceError: If the drive cannot be written.
        """

    def free_bytes(self) -> int:
        """Measure the space left.

        Returns:
            What can still be written, including the reserved part.

        Raises:
            DeviceError: If the drive does not answer.
        """


class Link(Protocol):
    """One end of the connection between payload and ground. It may lose or repeat envelopes."""

    def send(self, data: bytes) -> bool:
        """Hand over one envelope for sending.

        Args:
            data: What `write_message` made.

        Returns:
            Whether it was taken. If not, there is no connection or the queue is full; try later.

        Raises:
            DeviceError: If the connection's hardware or driver fails.
        """

    def receive(self) -> bytes | None:
        """Take the oldest envelope that has arrived, without waiting for one.

        Returns:
            The bytes as they came, perhaps damaged, or nothing if none is there.

        Raises:
            DeviceError: If the connection's hardware or driver fails.
        """
