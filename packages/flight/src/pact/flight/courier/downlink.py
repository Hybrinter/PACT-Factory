"""Choosing images to send, and seeing each one through until the ground confirms it."""

from dataclasses import dataclass

from pact.common.contracts.configuration import StorageSettings
from pact.common.contracts.transfers import Announcement, Chunk, Receipt
from pact.common.contracts.units import Unitless
from pact.flight.courier.storage import StoredImage


@dataclass(frozen=True, slots=True, kw_only=True)
class Downlink:
    """A file on its way to the ground.

    Attributes:
        announcement: Sent first, and again until a receipt arrives.
        waiting: The indexes of the chunks still to send, in order.
        confirmed: Whether the ground has the whole file intact. Only then may an image's original
            be deleted (DAT-002).
    """

    announcement: Announcement
    waiting: tuple[int, ...]
    confirmed: bool


def choose_image(
    images: tuple[StoredImage, ...],
    wanted: tuple[str, ...],
    settings: StorageSettings,
    kind_draw: Unitless,
    image_draw: Unitless,
) -> StoredImage | None:
    """Pick the next image to send.

    Args:
        images: Everything on the drive.
        wanted: What the ground asked for by `image_id`, most important first. These come first.
        settings: The share of images without plumes, and how strongly to prefer better ones.
        kind_draw: Random, from 0 to below 1; decides between images with and without plumes.
        image_draw: Random, from 0 to below 1; decides among the images of that kind.

    Returns:
        An image that is not being sent yet, of the other kind if the drawn one has none left; or
        nothing if there is none at all.
    """
    raise NotImplementedError


def apply_receipt(downlink: Downlink, receipt: Receipt) -> Downlink:
    """Take note of what the ground has and what it lacks.

    Args:
        downlink: The file that the receipt is about.
        receipt: As it arrived.

    Returns:
        The same file with the missing chunks waiting again, or confirmed.

    Raises:
        ValueError: If the receipt is about another file.
    """
    raise NotImplementedError


def next_chunk(downlink: Downlink, data: bytes) -> tuple[Downlink, Chunk | None]:
    """Take the next piece to send.

    Args:
        downlink: The file to go on with.
        data: Its whole content.

    Returns:
        The file without that piece in its queue, and the piece; or nothing instead of a piece while
        only a receipt is outstanding.
    """
    raise NotImplementedError
