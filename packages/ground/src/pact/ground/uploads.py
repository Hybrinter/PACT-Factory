"""Fitting everything that goes up into what the uplink allows (DAT-001)."""

from pact.common.contracts.sending import Outgoing
from pact.ground.settings import GroundSettings


def weekdays_needed(size: int, settings: GroundSettings) -> int:
    """Work out how long an upload takes, for example to choose between models (TRK-002).

    Args:
        size: Of the file in bytes.
        settings: The bytes of a weekday, and how many of them to keep free.

    Returns:
        Whole weekdays, at least 1.

    Raises:
        ValueError: If `size` is negative.
    """
    raise NotImplementedError


def share_budget(files: tuple[Outgoing, ...], bytes_left: int) -> tuple[Outgoing, ...]:
    """Choose which files may send their next chunk today.

    Args:
        files: All that are on their way, most important first.
        bytes_left: What is left of today's budget after commands.

    Returns:
        Those whose next chunk still fits, in the same order.
    """
    raise NotImplementedError
