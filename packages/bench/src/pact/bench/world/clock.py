"""Time that passes only when the bench says so."""

import math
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
        self._first_utc = true_utc
        self._utc_error = utc_error
        self._elapsed = Seconds(0.0)
        self._started_at = Seconds(0.0)

    def advance(self, duration: Seconds) -> None:
        """Let time pass.

        Args:
            duration: Finite and not negative. The clock keeps whole nanoseconds, so that many short
                steps add up exactly.

        Raises:
            ValueError: If it is negative or not finite.
        """
        if not 0 <= float(duration) < math.inf:
            raise ValueError(f"time cannot advance by {duration} s")
        self._elapsed = Seconds(round(float(self._elapsed + duration), 9))

    def restart(self) -> None:
        """Set the uptime back to 0, as a start of the computer does."""
        self._started_at = self._elapsed

    def elapsed(self) -> Seconds:
        """Read the time that the simulated devices go by, which no restart sets back.

        Returns:
            Seconds since the simulation began.
        """
        return self._elapsed

    def true_utc(self) -> Seconds:
        """Look at the real time, which flight software cannot know.

        Returns:
            Seconds since 1970-01-01 00:00 UTC, without the computer's error.
        """
        return self._first_utc + self._elapsed

    @override
    def utc(self) -> Seconds:
        return self.true_utc() + self._utc_error

    @override
    def uptime(self) -> Seconds:
        return self._elapsed - self._started_at
