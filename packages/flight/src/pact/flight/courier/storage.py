"""Which images lie on the drive, and which have to go when it fills up."""

from dataclasses import dataclass
from enum import StrEnum

from pact.common.contracts.configuration import StorageSettings
from pact.common.contracts.images import ImageRecord


class Stage(StrEnum):
    """What is happening to an image on board.

    `STORED` stays until space is needed, and `SENDING` until the ground confirms it (DAT-002).
    """

    STORED = "stored"
    SENDING = "sending"


@dataclass(frozen=True, slots=True, kw_only=True)
class StoredImage:
    """One matched pair on the imagery drive.

    Attributes:
        record: What is known about it.
        file_name: Where it lies.
        size: Of the file, in bytes.
        stage: Only a `STORED` one may be deleted for space.
    """

    record: ImageRecord
    file_name: str
    size: int
    stage: Stage


def choose_deletions(
    images: tuple[StoredImage, ...], free_bytes: int, settings: StorageSettings
) -> tuple[StoredImage, ...]:
    """Pick what to delete so that the reserved space is free again (DAT-003, DAT-005).

    Args:
        images: Everything on the drive.
        free_bytes: Space left, with the reserved part included.
        settings: The reserve, and the share of images without plumes to keep.

    Returns:
        As few images as needed, in the order to delete them; empty if there is space enough. First
        those without plumes, down to their share. Then both kinds alike, plume images of the
        lowest quality first. None that is being sent.
    """
    raise NotImplementedError
