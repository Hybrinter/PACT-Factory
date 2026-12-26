"""Choosing which images to send. `pact.common.contracts.sending` then sees each one through."""

from pact.common.contracts.configuration import StorageSettings
from pact.common.contracts.units import Unitless
from pact.flight.courier.storage import StoredImage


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
