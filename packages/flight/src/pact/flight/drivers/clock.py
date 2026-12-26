"""The clocks of the computer that flies."""

from typing import override

from pact.common.contracts.devices import Clock
from pact.common.contracts.units import Seconds


class ComputerClock(Clock):
    """The clocks of the operating system. How UTC gets there is still open (TRK-004)."""

    @override
    def utc(self) -> Seconds:
        raise NotImplementedError

    @override
    def uptime(self) -> Seconds:
        raise NotImplementedError
