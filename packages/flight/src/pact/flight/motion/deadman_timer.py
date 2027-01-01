"""Noticing that the ground has been silent for too long (SAF-007)."""

import math

from pact.common.contracts.units import Seconds
from pact.common.fixed_values import GROUND_CONTACT_TIMEOUT


def contact_time_left(last_contact: Seconds, uptime: Seconds) -> Seconds:
    """Work out how long the ground may still stay silent.

    Args:
        last_contact: When the last valid ground message came, since the computer started. Before
            the first one, the start itself counts.
        uptime: The present, since the computer started. Read it after the messages, or a message
            that has just come lies in the future.

    Returns:
        From `GROUND_CONTACT_TIMEOUT` down to 0, and never below. At 0 the payload enters safe mode.

    Raises:
        ValueError: If the last contact lies in the future, which could keep the timer from ever
            running out, or a time is not finite. Catch it: without `motion`, nothing can stop
            the gimbal.
    """
    if not -math.inf < float(last_contact) <= float(uptime) < math.inf:
        raise ValueError("the last contact has to lie in the past, and both times must be finite")
    return max(Seconds(0.0), GROUND_CONTACT_TIMEOUT - (uptime - last_contact))
