"""Judging how useful an image is, with the same yardstick on board and in training."""

from pact.common.contracts.images import ImagePixels, Quality


def judge_quality(image: ImagePixels) -> Quality:
    """Measure blur, clouds and exposure, and sum them up in one score.

    Args:
        image: Four channels, from `align`.

    Returns:
        Shares and scores from 0 to 1. Whether there is a plume makes no difference.

    Raises:
        ValueError: If the image is empty or does not have four channels.
    """
    raise NotImplementedError
