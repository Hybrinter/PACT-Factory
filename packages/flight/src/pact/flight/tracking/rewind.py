"""Choosing how fast to rewind (TRK-010)."""

from pact.common.contracts.configuration import TrackingSettings
from pact.common.contracts.units import RadiansPerSecond, Seconds
from pact.flight.tracking.geometry import View


def rewind_rate(
    ground_rate: RadiansPerSecond, exposure: Seconds, view: View, settings: TrackingSettings
) -> RadiansPerSecond:
    """Find the highest speed at which images still stay sharp enough.

    Args:
        ground_rate: How fast the ground passes by at the present angle, from `rate_towards`. It
            adds to the speed of the gimbal, because a rewind turns against it.
        exposure: The longer one of the two cameras.
        view: Of the aligned image, which turns an angle into pixels.
        settings: The usual speed of a rewind and the largest smear.

    Returns:
        A positive speed of at most `settings.rewind_rate`. If the ground alone smears the image too
        much, exactly that one, as a slower rewind could not prevent it.

    Raises:
        ValueError: If `exposure` is not positive.
    """
    raise NotImplementedError
