"""Laying the SWIR image over the visible one, so that a pixel means the same place in both."""

from dataclasses import dataclass

from pact.common.contracts.images import ImagePixels
from pact.common.contracts.units import Pixels, Radians, Unitless


@dataclass(frozen=True, slots=True, kw_only=True)
class Alignment:
    """How the SWIR camera sits relative to the visible one, measured in their images.

    To find a point of the visible image in the SWIR image: rotate it about the center, scale it,
    then shift it.

    Attributes:
        rotation: Positive turns clockwise as seen in the image.
        scale: SWIR pixels for each visible pixel; below 1, because SWIR has the lower resolution.
        row_shift: Downwards, in SWIR pixels.
        column_shift: To the right, in SWIR pixels.
    """

    rotation: Radians
    scale: Unitless
    row_shift: Pixels
    column_shift: Pixels


def align(visible: ImagePixels, swir: ImagePixels, alignment: Alignment) -> ImagePixels:
    """Combine both calibrated images of a matched pair into one.

    Args:
        visible: Three channels, from `calibrate`.
        swir: One channel, from `calibrate`.
        alignment: From the calibration that both images were corrected with.

    Returns:
        Values by row, column and channel: red, green, blue, SWIR. It covers only the area that
        both cameras saw, at the resolution of the visible one.

    Raises:
        ValueError: If a channel count is wrong or the two images do not overlap.
    """
    raise NotImplementedError
