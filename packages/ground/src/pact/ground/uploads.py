"""Planning how long an upload takes with what the uplink allows (DAT-001)."""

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
