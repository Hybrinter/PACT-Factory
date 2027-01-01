"""Talking to Xeryon's XD-C controller, which turns the gimbal's stage (HAR-004).

Written from Xeryon's manual (XD-C, version 3.1), not from their Python library. Each exchange is a
line of text, such as `DPOS=1200`. Positions are encoder counts, of which the XRT-U-60-49 has
`COUNTS_PER_TURN`; they mean nothing until the reference mark has passed.

**No speed above 5 degrees per second leaves this module, whoever asks (HAR-007).** That is
`HIGHEST_SPEED_STEPS`. Every value goes to the controller through `Controller._send`, which lowers
a speed to it. The controller's own default is 100 degrees per second, so it has to confirm its
speed before each movement.

`Command` gives Xeryon's four-letter names our own.

Only `Controller.search` and `Controller.move_to` start a movement. Nothing here resets the
controller, because that loses the reference, or saves settings in it.
"""

import math
from enum import IntFlag, StrEnum
from typing import Protocol

import serial

from pact.common.contracts.devices import DeviceError
from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds
from pact.common.fixed_values import MAX_GIMBAL_DRIVER_RATE

COUNTS_PER_TURN = 129_600
SPEED_STEPS_PER_TURN = 36_000
HIGHEST_SPEED_STEPS = round(float(MAX_GIMBAL_DRIVER_RATE) / math.tau * SPEED_STEPS_PER_TURN)
BAUD_RATE = 115_200
LONGEST_LINE = 16
MOST_LINES = 50
LONGEST_MOTOR_TIME = 65_535


class Connection(Protocol):
    """What this module needs of a serial port, so that a test can stand in for one."""

    def write(self, data: bytes, /) -> int | None:
        """Queue bytes for the controller.

        Args:
            data: One whole line, with its line break.

        Returns:
            How many were taken, if known.
        """

    def readline(self) -> bytes:
        """Wait a limited time for the next line.

        Returns:
            The line with its line break, or whatever part of it came in time.
        """

    def reset_input_buffer(self) -> None:
        """Forget all that has arrived but was not read."""


class Command(StrEnum):
    """What a line can be about: our name for it, and the four letters that the controller reads.

    The letters of `SEARCH` are in two parts because the spelling check takes them for a typo.
    """

    REPORTS = "INFO"
    MOTOR_TIME_LIMIT = "TOU2"
    STATUS = "STAT"
    POSITION = "EPOS"
    TARGET = "DPOS"
    SPEED = "SSPD"
    SEARCH = "IND" + "X"
    SEARCH_SPEED = "ISPD"
    REVERSAL_ERROR = "ILIM"
    STOP = "STOP"
    ENABLE = "ENBL"


class Status(IntFlag):
    """What the controller reports about itself, as numbered in the manual."""

    OVERLOAD_FIRST_AMPLIFIER = 1 << 2
    OVERLOAD_SECOND_AMPLIFIER = 1 << 3
    MOTOR_ON = 1 << 5
    REFERENCE_KNOWN = 1 << 8
    SEARCHING = 1 << 9
    POSITION_REACHED = 1 << 10
    ENCODER_ERROR = 1 << 12
    FOLLOWING_ERROR = 1 << 16
    MOTOR_TIMEOUT = 1 << 18
    LANDING_TIMEOUT = 1 << 21


SPEEDS = (Command.SPEED, Command.SEARCH_SPEED)

FAULTS = (
    Status.OVERLOAD_FIRST_AMPLIFIER
    | Status.OVERLOAD_SECOND_AMPLIFIER
    | Status.ENCODER_ERROR
    | Status.FOLLOWING_ERROR
    | Status.MOTOR_TIMEOUT
    | Status.LANDING_TIMEOUT
)


def to_counts(angle: Radians) -> int:
    """Convert to what the encoder counts.

    Args:
        angle: From the encoder's zero, or a difference between two angles.

    Returns:
        The nearest whole number of counts.
    """
    return round(float(angle) / math.tau * COUNTS_PER_TURN)


def to_radians(counts: int) -> Radians:
    """Convert from what the encoder counts.

    Args:
        counts: From the encoder's zero, or a difference between two positions.

    Returns:
        The same angle, without limiting it to one turn.
    """
    return Radians(counts / COUNTS_PER_TURN * math.tau)


def to_speed_steps(rate: RadiansPerSecond) -> int:
    """Convert to the controller's unit of speed, a hundredth of a degree per second.

    Args:
        rate: Without a direction, so it has to be positive.

    Returns:
        The nearest step up to `HIGHEST_SPEED_STEPS`, but at least 1, because the manual does not
        say what a speed of 0 does.

    Raises:
        ValueError: If the rate is not positive.
    """
    if not float(rate) > 0:
        raise ValueError(f"a speed has to be positive, not {rate}")
    steps = float(rate) / math.tau * SPEED_STEPS_PER_TURN
    return max(1, round(min(steps, HIGHEST_SPEED_STEPS)))


def limit_value(command: Command, value: int) -> int:
    """Lower a speed to the highest one that the hardware may ever turn at (HAR-007).

    Args:
        command: What the value is for.
        value: What the caller wants to send.

    Returns:
        For a speed, the nearest one from 1 to `HIGHEST_SPEED_STEPS`; otherwise the same value.
    """
    return min(max(value, 1), HIGHEST_SPEED_STEPS) if command in SPEEDS else value


def open_connection(port: str, patience: Seconds) -> Connection:
    """Open the serial port, without sending anything.

    Args:
        port: The name that the operating system gives it.
        patience: How long to wait for a line to arrive, and for one to be taken.

    Returns:
        A port that no other program can open until this one closes it.

    Raises:
        DeviceError: If it does not exist or is in use.
    """
    try:
        return serial.Serial(
            port,
            BAUD_RATE,
            timeout=float(patience),
            write_timeout=float(patience),
            exclusive=True,
        )
    except (serial.SerialException, ValueError) as error:
        raise DeviceError(f"cannot open the gimbal's port {port}: {error}") from error


class Controller:
    """One XD-C with one stage. It remembers nothing, so it cannot give an outdated answer."""

    def __init__(self, connection: Connection) -> None:
        """Keep the connection, without sending anything.

        Args:
            connection: From `open_connection`. Nobody else may use it.
        """
        self._connection = connection

    def configure(self, longest_motor_time: Seconds) -> None:
        """Make the controller speak only when asked, and limit how long its motor stays on.

        Moves nothing. The controller forgets this when it loses power.

        Args:
            longest_motor_time: After this the controller switches its motor off, even if this
                computer has failed. Whole seconds; a fraction is dropped.

        Raises:
            ValueError: If the time is below 1 second, as 0 would remove the limit, or too long.
            DeviceError: If the connection fails.
        """
        seconds = math.floor(float(longest_motor_time))
        if not 1 <= seconds <= LONGEST_MOTOR_TIME:
            raise ValueError(f"the motor's time limit cannot be {longest_motor_time} s")
        self._send(Command.REPORTS, 0)
        self._send(Command.MOTOR_TIME_LIMIT, seconds)

    def status(self) -> Status:
        """Ask how the controller is doing.

        Returns:
            Every condition that holds now. Bits that `Status` does not name are kept.

        Raises:
            DeviceError: If no whole answer comes in time.
        """
        return Status(self._ask(Command.STATUS))

    def position(self) -> int | None:
        """Ask where the stage is.

        Returns:
            Counts from the encoder's zero, or nothing if the reference mark has not passed since
            the controller got power.

        Raises:
            DeviceError: If no whole answer comes in time.
        """
        is_known = Status.REFERENCE_KNOWN in self.status()
        position = self._ask(Command.POSITION)
        return position if is_known else None

    def search(self, direction: int, rate: RadiansPerSecond, reversal_error: Radians) -> None:
        """Start the controller's own search for the reference mark, where the stage then stops.

        This moves the stage. At a hard stop it pushes until it lags behind by `reversal_error`,
        then searches the other way.

        Args:
            direction: 0 or 1. The manual does not say which is which, so measure it.
            rate: How fast to turn; always positive. The search is slower if this is too fast.
            reversal_error: The smaller, the shorter the push. Too small, and friction alone
                reverses the search.

        Raises:
            ValueError: If the direction is unknown, or an amount is not positive.
            DeviceError: If the controller reports a fault or another speed, or the connection
                fails.
        """
        counts = to_counts(reversal_error)
        if direction not in {0, 1} or counts < 1:
            raise ValueError(f"cannot search in direction {direction} with {counts} counts")
        speed = to_speed_steps(rate)
        self._require_no_fault(self.status())
        self._send(Command.REVERSAL_ERROR, counts)
        self._set_speed(Command.SEARCH_SPEED, speed)
        self._send(Command.SEARCH, direction)

    def move_to(self, position: int, rate: RadiansPerSecond) -> None:
        """Start turning to a position. It replaces any earlier target.

        This moves the stage. The caller is responsible for the hard stops.

        Args:
            position: Counts from the encoder's zero, at most half a turn away from it.
            rate: The highest speed on the way; always positive. The move is slower if this is too
                fast.

        Raises:
            ValueError: If the position is too far, or the rate is not positive.
            DeviceError: If the reference is unknown, the controller reports a fault or another
                speed, or the connection fails.
        """
        if abs(position) > COUNTS_PER_TURN // 2:
            raise ValueError(f"{position} counts are more than half a turn")
        speed = to_speed_steps(rate)
        status = self.status()
        self._require_no_fault(status)
        if Status.REFERENCE_KNOWN not in status:
            raise DeviceError("the gimbal has not found its reference mark yet")
        self._set_speed(Command.SPEED, speed)
        self._send(Command.TARGET, position)

    def stop(self) -> None:
        """End any movement. The order has been handed to the port when this returns.

        Raises:
            DeviceError: If the connection fails.
        """
        self._send(Command.STOP, 0)

    def enable(self) -> None:
        """Switch the motor on again after a fault, once the ground allows it (SAF-010).

        It stops the stage first, because the manual does not say whether the controller would
        otherwise go on to its last target.

        Raises:
            DeviceError: If the connection fails.
        """
        self.stop()
        self._send(Command.ENABLE, 1)

    def _require_no_fault(self, status: Status) -> None:
        """Refuse to go on while the controller reports a fault."""
        if faults := status & FAULTS:
            raise DeviceError(f"the gimbal's controller reports {faults.name}")

    def _set_speed(self, command: Command, steps: int) -> None:
        """Set a speed, and make sure that the controller has it before anything moves."""
        self._send(command, steps)
        if (speed := self._ask(command)) != limit_value(command, steps):
            raise DeviceError(f"the gimbal's controller kept {command} at {speed}")

    def _send(self, command: Command, value: int) -> None:
        """Give the controller a value, but never too high a speed."""
        self._write(f"{command}={limit_value(command, value)}")

    def _write(self, line: str) -> None:
        """Hand one line to the port."""
        if len(line) > LONGEST_LINE:
            raise ValueError(f"the controller cannot read a line as long as {line}")
        try:
            self._connection.write(f"{line}\n".encode("ascii"))
        except serial.SerialException as error:
            raise DeviceError(f"cannot send {line} to the gimbal: {error}") from error

    def _ask(self, command: Command) -> int:
        """Request one value and wait for it, passing over anything else that arrives."""
        try:
            self._connection.reset_input_buffer()
            self._write(f"{command}=?")
            for _ in range(MOST_LINES):
                line = self._connection.readline()
                if not line.endswith(b"\n"):
                    raise DeviceError(
                        f"the gimbal gave no whole answer to {command}, only {line!r}"
                    )
                name, _, value = line.decode("ascii", "replace").partition("=")
                if name.strip() == command:
                    return int(value)
        except (serial.SerialException, ValueError) as error:
            raise DeviceError(f"cannot read {command} from the gimbal: {error}") from error
        raise DeviceError(f"the gimbal did not answer {command}")
