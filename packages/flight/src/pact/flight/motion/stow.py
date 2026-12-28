"""Turning the cameras to face ram, from wherever they are (SAF-003)."""

from pact.common.contracts.units import Radians
from pact.flight.motion.limits import STOW_RATE, Limits, Move, limit_move


def plan_stow(angle: Radians, limits: Limits) -> Move | None:
    """Choose the movement that brings the cameras to their resting place.

    Args:
        angle: Where the gimbal is now, off nadir.
        limits: Those of the gimbal. The stow ends at the highest angle.

    Returns:
        A movement from `limit_move`, which gets slower towards the end; or nothing if the angle is
        not finite. The gimbal then has to stop.
    """
    wanted = Move(off_nadir_angle=limits.highest, rate=STOW_RATE)
    return limit_move(wanted, angle, STOW_RATE, limits)


def is_at_stow(angle: Radians, limits: Limits) -> bool:
    """Tell whether the cameras face ram. They are stowed only if they have also stopped turning.

    Args:
        angle: Where the gimbal is now, off nadir.
        limits: Those of the gimbal.

    Returns:
        True if the angle differs from the highest one by at most the tolerance, even while the
        gimbal still turns.
    """
    return abs(angle - limits.highest) <= limits.tolerance
