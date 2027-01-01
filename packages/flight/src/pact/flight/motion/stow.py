"""Turning the cameras to face forward, from wherever they are (SAF-003)."""

from pact.common.contracts.units import Radians
from pact.common.fixed_values import MAX_GIMBAL_STOW_RATE
from pact.flight.motion.limits import Limits, Move, limit_move


def plan_stow(angle: Radians, limits: Limits) -> Move | None:
    """Choose the movement that brings the cameras to their resting place.

    Args:
        angle: Where the gimbal is now.
        limits: Those of the gimbal. The stow ends at the lowest angle.

    Returns:
        A movement from `limit_move`, which gets slower towards the end; or nothing if the angle is
        not finite. The gimbal then has to stop.
    """
    wanted = Move(gimbal_angle=limits.lowest, rate=MAX_GIMBAL_STOW_RATE)
    return limit_move(wanted, angle, MAX_GIMBAL_STOW_RATE, limits)


def is_at_stow(angle: Radians, limits: Limits) -> bool:
    """Tell whether the cameras face forward. To be stowed, they also have to stop turning.

    Args:
        angle: Where the gimbal is now.
        limits: Those of the gimbal.

    Returns:
        True if the angle differs from the lowest one by at most the tolerance, even while the
        gimbal still turns.
    """
    return abs(angle - limits.lowest) <= limits.tolerance
