"""A gimbal with a real angle, which flight software learns only from its encoder."""

from dataclasses import dataclass
from typing import override

from pact.bench.world.clock import SimulatedClock
from pact.common.contracts.devices import Gimbal
from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class Mechanics:
    """What the simulated stage can and cannot do. All angles are off nadir.

    Attributes:
        nadir_stop: Where the hard stop near nadir is.
        ram_stop: Where the hard stop near ram is.
        reference: Where the encoder's mark is, fixed when the payload is mounted (HAR-005).
        highest_rate: The fastest it can turn.
        longest_run: After this time without a pause, the controller switches the motor off.
    """

    nadir_stop: Radians
    ram_stop: Radians
    reference: Radians
    highest_rate: RadiansPerSecond
    longest_run: Seconds


class SimulatedGimbal(Gimbal):
    """Turns as time passes, and remembers contacts with a hard stop."""

    def __init__(self, mechanics: Mechanics, clock: SimulatedClock, true_angle: Radians) -> None:
        """Power the stage up at rest. It does not know its angle yet.

        Args:
            mechanics: Its limits.
            clock: Moves it.
            true_angle: Where it rests.
        """
        raise NotImplementedError

    def true_angle(self) -> Radians:
        """Look at the real angle, which flight software cannot know.

        Returns:
            The off-nadir angle now.
        """
        raise NotImplementedError

    def stop_contacts(self) -> int:
        """Count how often the stage ran into a hard stop, except while searching for its reference.

        Returns:
            The number since the simulation began; a safe run has 0.
        """
        raise NotImplementedError

    def cut_power(self) -> None:
        """Hold the present angle and forget the reference (SAF-006)."""
        raise NotImplementedError

    def switch_motor_off(self, reason: str) -> None:
        """Protect the motor as the controller would, which is a fault (SAF-010).

        Args:
            reason: What `fault` says until it is cleared.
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

    @override
    def fault(self) -> str | None:
        raise NotImplementedError

    @override
    def clear_fault(self) -> None:
        raise NotImplementedError
