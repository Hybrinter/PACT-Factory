"""Choosing which images people should label, and checking how well they agree."""

from pact.common.contracts.labels import Label
from pact.common.contracts.units import Unitless
from pact.ground.catalogue import Entry


def next_to_label(
    entries: tuple[Entry, ...], labels: tuple[Label, ...], count: int
) -> tuple[Entry, ...]:
    """Pick the images from whose labels a model would learn most.

    Args:
        entries: The whole catalogue.
        labels: All that exist so far.
        count: How many to pick at most.

    Returns:
        Images that are here and have no label, those first about which the model was least sure.
        Some that it found empty are always among them, to discover plumes that it missed.
    """
    raise NotImplementedError


def agreement(first: Label, second: Label) -> Unitless:
    """Compare two people's answers for the same image.

    Args:
        first: One answer.
        second: The other one.

    Returns:
        The pixels marked by both, divided by those marked by either, from 0 to 1. It is 1 if
        both saw no plume.

    Raises:
        ValueError: If the labels are for different images or sizes.
    """
    raise NotImplementedError
