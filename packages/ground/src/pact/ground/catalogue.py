"""Knowing about every image that the payload has reported, whether it came down or not."""

from dataclasses import dataclass

from pact.common.contracts.images import ImageRecord
from pact.common.contracts.units import Seconds, Unitless


@dataclass(frozen=True, slots=True, kw_only=True)
class Entry:
    """One image as the ground knows it.

    Attributes:
        record: As the payload described it.
        file_name: Where the downlinked file lies, or nothing while it is not here.
        received_at: When the file was complete, or nothing while it is not here.
    """

    record: ImageRecord
    file_name: str | None
    received_at: Seconds | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Query:
    """What to look for. An image has to meet every condition that is set.

    Attributes:
        after: The earliest exposure, or nothing for no limit.
        before: The latest exposure, or nothing for no limit.
        least_quality: The lowest score, from 0 to 1.
        with_plumes: Only images with plumes, only those without, or nothing for both.
    """

    after: Seconds | None
    before: Seconds | None
    least_quality: Unitless
    with_plumes: bool | None


def search(entries: tuple[Entry, ...], query: Query) -> tuple[Entry, ...]:
    """Find images by what is known about them.

    Args:
        entries: The whole catalogue.
        query: The conditions.

    Returns:
        All that meet them, oldest exposure first.
    """
    raise NotImplementedError


def write_catalogue(entries: tuple[Entry, ...]) -> bytes:
    """Turn the catalogue into a file that people can read as well.

    Args:
        entries: In any order.

    Returns:
        JSON in UTF-8, oldest exposure first.
    """
    raise NotImplementedError


def read_catalogue(data: bytes) -> tuple[Entry, ...]:
    """Open a file made by `write_catalogue`.

    Args:
        data: The whole content of the file.

    Returns:
        Every image in it, oldest exposure first.

    Raises:
        ValueError: If the file is damaged or names an image twice.
    """
    raise NotImplementedError
