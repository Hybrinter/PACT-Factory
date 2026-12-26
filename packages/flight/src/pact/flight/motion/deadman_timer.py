"""Noticing that the ground has been silent for too long (SAF-007)."""

from pact.common.contracts.units import Seconds

CONTACT_LIMIT = Seconds(21 * 24 * 60 * 60)


def contact_time_left(last_contact: Seconds, uptime: Seconds) -> Seconds:
    """Work out how long the ground may still stay silent.

    Args:
        last_contact: When the last valid ground message came, since the computer started. Before
            the first one, the start itself counts.
        uptime: The present, since the computer started.

    Returns:
        From `CONTACT_LIMIT` down to 0, and never below. At 0 the payload enters safe mode.

    Raises:
        ValueError: If the last contact lies in the future.
    """
    raise NotImplementedError
