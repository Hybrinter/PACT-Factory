"""An invented link between payload and ground. The real one is confidential and not described.

Each direction carries one message after another. Which ones are lost or damaged follows from the
seed and the number of the message alone, so other settings do not change it.
"""

import hashlib
from collections import deque
from dataclasses import dataclass
from typing import override

from pact.bench.world.clock import SimulatedClock
from pact.common.contracts.devices import Link
from pact.common.contracts.units import Seconds, Unitless


@dataclass(frozen=True, slots=True, kw_only=True)
class Conditions:
    """How good the invented link is, in both directions.

    Attributes:
        delay: How long a message travels after its last byte was sent; not negative.
        bytes_per_second: What it carries while it is up; at least 1.
        queue_bytes: While this much or more waits to be sent, an end takes no further message. At
            least 1.
        lost: The share of messages that never arrive, from 0 to 1.
        damaged: The share of the others that arrives with wrong bytes, from 0 to 1.
        seed: Decides which ones.
    """

    delay: Seconds
    bytes_per_second: int
    queue_bytes: int
    lost: Unitless
    damaged: Unitless
    seed: int


class _Line:
    """One direction of the link, with all that is waiting, under way or not read yet."""

    def __init__(self, name: str, conditions: Conditions, clock: SimulatedClock) -> None:
        """Start empty. The name makes the two directions lose different messages."""
        self._name = name
        self._conditions = conditions
        self._clock = clock
        self._messages_taken = 0
        self._busy_until = clock.elapsed()
        self._down_until = clock.elapsed()
        self._arrivals: deque[tuple[Seconds, bytes]] = deque()

    def interrupt(self, duration: Seconds) -> None:
        """Drop what has not arrived yet, and refuse messages for a while."""
        now = self._clock.elapsed()
        self._down_until = max(self._down_until, now + duration)
        self._busy_until = now
        self._arrivals = deque(arrival for arrival in self._arrivals if arrival[0] <= now)

    def take(self, data: bytes) -> bool:
        """Queue a message, unless the line is down or too much is waiting already."""
        now = self._clock.elapsed()
        starts_at = max(now, self._busy_until)
        waiting = round(float(starts_at - now) * self._conditions.bytes_per_second, 3)
        if now < self._down_until or waiting >= self._conditions.queue_bytes:
            return False
        self._messages_taken += 1
        self._busy_until = starts_at + Seconds(len(data) / self._conditions.bytes_per_second)
        if self._chance("lost") >= self._conditions.lost:
            is_damaged = self._chance("damaged") < self._conditions.damaged
            arriving = self._damage(data) if is_damaged and data else data
            arrives_at = round(float(self._busy_until + self._conditions.delay), 9)
            self._arrivals.append((Seconds(arrives_at), arriving))
        return True

    def give(self) -> bytes | None:
        """Hand out the oldest message that has arrived."""
        if not self._arrivals or self._arrivals[0][0] > self._clock.elapsed():
            return None
        return self._arrivals.popleft()[1]

    def _chance(self, purpose: str) -> Unitless:
        """Draw a number from 0 to just below 1 that depends only on the seed and the message."""
        key = f"{self._conditions.seed}/{self._name}/{self._messages_taken}/{purpose}"
        return int.from_bytes(hashlib.sha256(key.encode()).digest()[:6]) / 2**48

    def _damage(self, data: bytes) -> bytes:
        """Turn over a single bit, the damage that is hardest to notice."""
        bit = int(self._chance("bit") * len(data) * 8)
        damaged = bytearray(data)
        damaged[bit // 8] ^= 1 << bit % 8
        return bytes(damaged)


class LinkEnd(Link):
    """One of the two ends, made by `simulated_link`."""

    def __init__(self, outgoing: _Line, incoming: _Line) -> None:
        """Attach the end to both directions.

        Args:
            outgoing: The other end's `incoming`.
            incoming: The other end's `outgoing`.
        """
        self._outgoing = outgoing
        self._incoming = incoming

    def interrupt(self, duration: Seconds) -> None:
        """Take the link down for a while, in both directions.

        Messages under way or waiting to be sent are lost. One that has arrived can still be read,
        however much later: it may be an old order that reaches a payload after its restart.

        Args:
            duration: From now on; not negative. An earlier interruption that lasts longer goes on.

        Raises:
            ValueError: If the duration is negative.
        """
        if not float(duration) >= 0:
            raise ValueError(f"a link cannot be down for {duration} s")
        self._outgoing.interrupt(duration)
        self._incoming.interrupt(duration)

    @override
    def send(self, data: bytes) -> bool:
        return self._outgoing.take(data)

    @override
    def receive(self) -> bytes | None:
        return self._incoming.give()


def simulated_link(conditions: Conditions, clock: SimulatedClock) -> tuple[LinkEnd, LinkEnd]:
    """Make both ends of a connection that works from the start.

    Args:
        conditions: The same in both directions.
        clock: Decides when messages arrive.

    Returns:
        The payload's end and the ground's end.

    Raises:
        ValueError: If a condition is out of its range.
    """
    shares_are_valid = 0 <= conditions.lost <= 1 and 0 <= conditions.damaged <= 1
    has_capacity = min(conditions.bytes_per_second, conditions.queue_bytes) >= 1
    if not (shares_are_valid and has_capacity and float(conditions.delay) >= 0):
        raise ValueError(f"a link cannot work with {conditions}")
    down = _Line("down", conditions, clock)
    up = _Line("up", conditions, clock)
    return LinkEnd(down, up), LinkEnd(up, down)
