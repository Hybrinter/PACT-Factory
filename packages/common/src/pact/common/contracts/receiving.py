"""Collecting the chunks of a file over days, across interruptions and restarts (DAT-001)."""

from dataclasses import dataclass

from pact.common.contracts.devices import Storage
from pact.common.contracts.transfers import Announcement, Chunk, Receipt


@dataclass(frozen=True, slots=True, kw_only=True)
class Incoming:
    """A file that is not complete yet.

    Attributes:
        announcement: What the file will be.
        received: The indexes of the chunks that are safely stored.
    """

    announcement: Announcement
    received: frozenset[int]


def resume_receiving(storage: Storage) -> tuple[Incoming, ...]:
    """Find out after a start which files were on their way.

    Args:
        storage: Where chunks are kept.

    Returns:
        Every announced file that is not complete, by the name of its transfer.

    Raises:
        DeviceError: If the drive cannot be read.
    """
    raise NotImplementedError


def keep_chunk(incoming: Incoming, chunk: Chunk, storage: Storage) -> Incoming:
    """Store a chunk before it is acknowledged.

    Args:
        incoming: The file it belongs to.
        chunk: New or repeated.
        storage: Where chunks are kept.

    Returns:
        The file with this chunk counted as received.

    Raises:
        ValueError: If the chunk belongs to another file or has the wrong length.
        DeviceError: If the drive cannot be written.
    """
    raise NotImplementedError


def finish_receiving(incoming: Incoming, storage: Storage) -> Receipt:
    """Put the file together if all chunks are there, and tell the sender how it stands.

    Args:
        incoming: In any state.
        storage: Where chunks are kept, and the finished file afterwards.

    Returns:
        What is missing. If the digest of the whole file is wrong, that is every chunk.

    Raises:
        DeviceError: If the drive cannot be read or written.
    """
    raise NotImplementedError
