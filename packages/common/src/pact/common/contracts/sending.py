"""Seeing a file through until the other side confirms it, whichever side sends."""

from dataclasses import dataclass

from pact.common.contracts.transfers import Announcement, Chunk, Receipt


@dataclass(frozen=True, slots=True, kw_only=True)
class Outgoing:
    """A file on its way to the other side.

    Attributes:
        announcement: Sent first, and again until a receipt arrives.
        waiting: The indexes of the chunks still to send, in order.
        confirmed: Whether the other side has the whole file intact. Only then may an image's
            original be deleted (DAT-002).
    """

    announcement: Announcement
    waiting: tuple[int, ...]
    confirmed: bool


def apply_receipt(outgoing: Outgoing, receipt: Receipt) -> Outgoing:
    """Take note of what the other side has and what it lacks.

    Args:
        outgoing: The file that the receipt is about.
        receipt: As it arrived.

    Returns:
        The same file with the missing chunks waiting again, or confirmed.

    Raises:
        ValueError: If the receipt is about another file.
    """
    raise NotImplementedError


def next_chunk(outgoing: Outgoing, data: bytes) -> tuple[Outgoing, Chunk | None]:
    """Take the next piece to send.

    Args:
        outgoing: The file to go on with.
        data: Its whole content.

    Returns:
        The file without that piece in its queue, and the piece; or nothing instead of a piece while
        only a receipt is outstanding.
    """
    raise NotImplementedError
