"""Turning the cameras to face ram, from wherever they are (SAF-003)."""

from pact.common.contracts.units import Radians, RadiansPerSecond
from pact.flight.motion.limits import Limits, Move


def plan_stow(angle: Radians, limits: Limits) -> Move:
    """Choose the movement that brings the cameras to their resting place.

    Args:
        angle: Where the gimbal is now, off nadir.
        limits: Those of the gimbal. The stow ends at the highest angle.

    Returns:
        A movement that slows down before the end of the range, so that it cannot hit the stop.
    """
    raise NotImplementedError


def is_stowed(angle: Radians, rate: RadiansPerSecond, limits: Limits) -> bool:
    """Tell whether the cameras have arrived.

    Args:
        angle: Where the gimbal is now, off nadir.
        rate: How fast it is turning.
        limits: Those of the gimbal.

    Returns:
        True if the gimbal rests at the highest angle, within the accuracy of its encoder.
    """
    raise NotImplementedError
