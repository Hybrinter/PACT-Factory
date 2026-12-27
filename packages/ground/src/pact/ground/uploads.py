"""Fitting everything that goes up into what the uplink allows (DAT-001)."""

from pact.common.contracts.sending import Outgoing

WEEKDAY_BYTES = 5_000_000


def weekdays_needed(size: int, reserved: int) -> int:
    """Work out how long an upload takes, for example to choose between models (TRK-002).

    Args:
        size: Of the file in bytes.
        reserved: Bytes of each weekday to keep free for commands and orbit data.

    Returns:
        Whole weekdays, at least 1.

    Raises:
        ValueError: If the reserve leaves nothing for the file.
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
