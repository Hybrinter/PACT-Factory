"""Collecting the chunks of an upload over days, across interruptions and restarts (DAT-001)."""

from dataclasses import dataclass

from pact.common.contracts.devices import Storage
from pact.common.contracts.transfers import Announcement, Chunk, Receipt


@dataclass(frozen=True, slots=True, kw_only=True)
class Upload:
    """A file from the ground that is not complete yet.

    Attributes:
        announcement: What the file will be.
        received: The indexes of the chunks that are safely stored.
    """

    announcement: Announcement
    received: frozenset[int]


def resume_uploads(uploads: Storage) -> tuple[Upload, ...]:
    """Find out after a start which uploads were under way.

    Args:
        uploads: Where chunks are kept.

    Returns:
        Every announced file that is not complete, by the name of its transfer.

    Raises:
        DeviceError: If the drive cannot be read.
    """
    raise NotImplementedError


def keep_chunk(upload: Upload, chunk: Chunk, uploads: Storage) -> Upload:
    """Store a chunk before it is acknowledged.

    Args:
        upload: The file it belongs to.
        chunk: New or repeated.
        uploads: Where chunks are kept.

    Returns:
        The upload with this chunk counted as received.

    Raises:
        ValueError: If the chunk belongs to another file or has the wrong length.
        DeviceError: If the drive cannot be written.
    """
    raise NotImplementedError


def finish_upload(upload: Upload, uploads: Storage) -> Receipt:
    """Put the file together if all chunks are there, and tell the ground how it stands.

    Args:
        upload: In any state.
        uploads: Where chunks are kept, and the finished file afterwards.

    Returns:
        What is missing. If the digest of the whole file is wrong, that is every chunk.

    Raises:
        DeviceError: If the drive cannot be read or written.
    """
    raise NotImplementedError
