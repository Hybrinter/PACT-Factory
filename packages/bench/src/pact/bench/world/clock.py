"""Time that passes only when the bench says so."""

from typing import override

from pact.common.contracts.devices import Clock
from pact.common.contracts.units import Seconds


class SimulatedClock(Clock):
    """Both clocks of a simulated computer, and the true time."""

    def __init__(self, true_utc: Seconds, utc_error: Seconds) -> None:
        """Start the computer at a given moment.

        Args:
            true_utc: The real date and time in the simulation.
            utc_error: How far the computer's own UTC is ahead of that.
        """
        raise NotImplementedError

    def advance(self, duration: Seconds) -> None:
        """Let time pass.

        Args:
            duration: Not negative.

        Raises:
            ValueError: If it is negative.
        """
        raise NotImplementedError

    def restart(self) -> None:
        """Set the uptime back to 0, as a start of the computer does."""
        raise NotImplementedError

    def true_utc(self) -> Seconds:
        """Look at the real time, which flight software cannot know.

        Returns:
            Seconds since 1970-01-01 00:00 UTC, without the computer's error.
        """
        raise NotImplementedError

    @override
    def utc(self) -> Seconds:
        raise NotImplementedError

    @override
    def uptime(self) -> Seconds:
        raise NotImplementedError
