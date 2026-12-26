"""Sending files of any size in chunks, so that an interruption costs only what was under way.

Both directions work alike. The sender announces a file and sends its chunks; the receiver
answers with receipts until nothing is missing.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum


class Content(StrEnum):
    """What a transferred file is for."""

    IMAGE = "image"
    LOG = "log"
    MODEL = "model"
    CALIBRATION = "calibration"


@dataclass(frozen=True, slots=True, kw_only=True)
class Announcement:
    """What the receiver must know before the first chunk.

    Attributes:
        transfer_id: Marks everything that belongs to this file. Never used twice.
        content: Decides what the receiver does with the file.
        name: An image's `image_id`, or the name of a model, calibration or log.
        size: The length of the whole file in bytes.
        chunk_size: The length of every chunk in bytes, except the last, which may be shorter.
        sha256: The digest of the whole file, as 64 hexadecimal digits in lower case.
    """

    transfer_id: str
    content: Content
    name: str
    size: int
    chunk_size: int
    sha256: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Chunk:
    """One piece of an announced file. Its damage in transit is found by the message around it.

    Attributes:
        transfer_id: The file it belongs to.
        index: Its place in the file, counted from 0.
        data: The bytes themselves.
    """

    transfer_id: str
    index: int
    data: bytes


@dataclass(frozen=True, slots=True, kw_only=True)
class Receipt:
    """What the receiver has so far.

    Attributes:
        transfer_id: The file in question.
        missing: The chunks to send, by index and in ascending order.
        intact: Whether the whole file has arrived and matches its digest. Only then may the sender
            delete the original (DAT-002).
    """

    transfer_id: str
    missing: tuple[int, ...]
    intact: bool


def announce(
    data: bytes, *, transfer_id: str, content: Content, name: str, chunk_size: int
) -> Announcement:
    """Describe a file that is about to be sent.

    Args:
        data: The whole file; it may not be empty.
        transfer_id: A mark that no other transfer has had.
        content: What the file is for.
        name: What the receiver should call it.
        chunk_size: The length of each chunk in bytes, at least 1.

    Returns:
        The announcement, with the size and digest of `data`.

    Raises:
        ValueError: If the file is empty or `chunk_size` is below 1.
    """
    raise NotImplementedError


def cut_chunk(data: bytes, announcement: Announcement, index: int) -> Chunk:
    """Take one piece out of an announced file.

    Args:
        data: The whole file, as it was announced.
        announcement: Gives the length of a chunk.
        index: Which piece, counted from 0.

    Returns:
        The piece. The last one of a file may be shorter than the others.

    Raises:
        ValueError: If the file has no such piece or differs in length from its announcement.
    """
    raise NotImplementedError


def missing_chunks(announcement: Announcement, received: Iterable[int]) -> tuple[int, ...]:
    """Work out which pieces still have to be sent.

    Args:
        announcement: Gives the number of pieces.
        received: The indexes that have arrived, in any order; repeated ones do no harm.

    Returns:
        The remaining indexes in ascending order, or an empty tuple once all have arrived.

    Raises:
        ValueError: If an index lies outside the file.
    """
    raise NotImplementedError


def join_chunks(announcement: Announcement, chunks: Iterable[Chunk]) -> bytes:
    """Put a file together again and compare it with its digest.

    Args:
        announcement: Gives the length and digest to expect.
        chunks: All pieces, in any order; repeated ones do no harm.

    Returns:
        The whole file, exactly as it was sent.

    Raises:
        ValueError: If a piece is missing or foreign, or the digest does not match.
    """
    raise NotImplementedError
