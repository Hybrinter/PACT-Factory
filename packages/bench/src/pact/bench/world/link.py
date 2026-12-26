"""An invented link between payload and ground. The real one is confidential and not described."""

from dataclasses import dataclass
from typing import override

from pact.bench.world.clock import SimulatedClock
from pact.common.contracts.devices import Link
from pact.common.contracts.units import Seconds, Unitless


@dataclass(frozen=True, slots=True, kw_only=True)
class Conditions:
    """How good the invented link is, in both directions.

    Attributes:
        delay: From sending to arrival.
        bytes_per_second: What it carries while it is up.
        lost: The share of messages that never arrive, from 0 to 1.
        damaged: The share that arrives with wrong bytes, from 0 to 1.
        seed: Decides which ones.
    """

    delay: Seconds
    bytes_per_second: int
    lost: Unitless
    damaged: Unitless
    seed: int


class LinkEnd(Link):
    """One of the two ends."""

    def __init__(self, conditions: Conditions, clock: SimulatedClock) -> None:
        """Create an end that is not connected to anything yet.

        Args:
            conditions: Alike for both ends.
            clock: Decides when messages arrive.
        """
        raise NotImplementedError

    def connect(self, other: "LinkEnd") -> None:
        """Join two ends, in both directions.

        Args:
            other: The opposite end, not connected yet either.

        Raises:
            ValueError: If one of them is connected already.
        """
        raise NotImplementedError

    def interrupt(self, duration: Seconds) -> None:
        """Take the link down for a while. Messages under way are lost.

        Args:
            duration: From now on.
        """
        raise NotImplementedError

    @override
    def send(self, data: bytes) -> bool:
        raise NotImplementedError

    @override
    def receive(self) -> bytes | None:
        raise NotImplementedError
