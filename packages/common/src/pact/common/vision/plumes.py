"""Turning the model's scores into plumes with a place and a size."""

from pact.common.contracts.configuration import DetectionSettings
from pact.common.contracts.images import ImagePixels, PlumeMask, PlumeRegion
from pact.common.contracts.units import Unitless
from pact.common.vision.model import Model


def make_mask(scores: ImagePixels, threshold: Unitless) -> PlumeMask:
    """Mark the pixels that the model is sure enough about.

    Args:
        scores: From 0 to 1 by row and column.
        threshold: The lowest score that counts.

    Returns:
        True where the score is at least `threshold`, by row and column.
    """
    raise NotImplementedError


def find_plumes(
    scores: ImagePixels, mask: PlumeMask, min_plume_pixels: int
) -> tuple[PlumeRegion, ...]:
    """Group marked pixels that touch, also at corners, and describe each group.

    Args:
        scores: From 0 to 1 by row and column.
        mask: From `make_mask`, for the same scores.
        min_plume_pixels: The fewest pixels that a group needs to count.

    Returns:
        The groups that count, largest first; empty if there are none.

    Raises:
        ValueError: If `scores` and `mask` have different shapes.
    """
    raise NotImplementedError


def detect(
    image: ImagePixels, model: Model, settings: DetectionSettings
) -> tuple[PlumeRegion, ...]:
    """Go all the way from an aligned image to its plumes: tiles, model, mask, groups.

    Args:
        image: Four channels, from `align`.
        model: Loaded and ready.
        settings: What counts as a plume.

    Returns:
        The plumes, largest first; empty if there are none.

    Raises:
        ValueError: If the image is smaller than one tile.
        RuntimeError: If the library that runs the model fails.
    """
    raise NotImplementedError
