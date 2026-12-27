"""Deciding the mode. Nothing else in the payload may do so."""

from pact.common.contracts.health import Mode
from pact.common.contracts.units import Seconds

FIRST_MODE = Mode.SAFE


def next_mode(
    mode: Mode, requests: tuple[Mode, ...], time_left: Seconds, *, has_fault: bool
) -> Mode:
    """Combine what the ground asked for with the deadman timer and with faults.

    Args:
        mode: The present one; `FIRST_MODE` after every start (SAF-001).
        requests: What the ground asked for since the last call, oldest first.
        time_left: From `contact_time_left`, after counting these requests as contact.
        has_fault: Whether there is a fault that these requests have not cleared.

    Returns:
        `SAFE` if no time is left or there is a fault (SAF-010), otherwise the newest request, or
        `mode` if there is none. Without a request, `SAFE` therefore never ends (SAF-008).
    """
    raise NotImplementedError
