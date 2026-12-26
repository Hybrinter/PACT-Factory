"""Carrying messages from one process to another on the same computer."""

from collections.abc import Sequence


class Channel[Message]:
    """One direction between two processes. A hung or crashed reader never blocks the writer."""

    def __init__(self, name: str, capacity: int) -> None:
        """Connect to a channel, and create it if the other side has not done so.

        Args:
            name: The same on both sides.
            capacity: How many messages may wait. Beyond that the oldest are dropped.

        Raises:
            DeviceError: If the operating system refuses.
        """
        raise NotImplementedError

    def post(self, messages: Sequence[Message]) -> None:
        """Hand over messages without waiting for the reader.

        Args:
            messages: In the order in which to read them.
        """
        raise NotImplementedError

    def collect(self) -> list[Message]:
        """Take everything that has arrived, without waiting.

        Returns:
            The messages, oldest first; empty if there are none.
        """
        raise NotImplementedError
