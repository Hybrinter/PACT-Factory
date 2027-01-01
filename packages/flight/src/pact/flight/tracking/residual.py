"""The Kalman filter that learns how far the plumes are from the orbit's prediction (TRK-008).

It estimates but does not control: nothing that the gimbal does changes the offset or the drift.
"""

from dataclasses import dataclass

from pact.common.contracts.configuration import EstimationSettings
from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds, Unitless


@dataclass(frozen=True, slots=True, kw_only=True)
class Residual:
    """What is left between the predicted and the true angle, along the track.

    Attributes:
        offset: The true angle minus the predicted one; positive if they are further
            from the stow.
        drift: How fast the offset changes. An error in the station's pitch causes most of it.
        offset_uncertainty: One standard deviation.
        drift_uncertainty: One standard deviation.
        correlation: Between the errors of offset and drift, from -1 to 1.
    """

    offset: Radians
    drift: RadiansPerSecond
    offset_uncertainty: Radians
    drift_uncertainty: RadiansPerSecond
    correlation: Unitless


def first_residual(plume_position_noise: Radians, settings: EstimationSettings) -> Residual:
    """Start at the anchor, about which nothing better is known yet.

    Args:
        plume_position_noise: That of the settings, as an angle.
        settings: The uncertainty of the drift.

    Returns:
        No offset and no drift, with the uncertainties of a single image and of a normal attitude.
    """
    raise NotImplementedError


def predict_residual(
    residual: Residual, duration: Seconds, settings: EstimationSettings
) -> Residual:
    """Let time pass without an image.

    Args:
        residual: As known at the start.
        duration: Not negative.
        settings: How fast the drift may change.

    Returns:
        An offset moved on by the drift, an unchanged drift, and larger uncertainties.

    Raises:
        ValueError: If `duration` is negative.
    """
    raise NotImplementedError


def correct_residual(
    residual: Residual, measured: Radians, since_last: Seconds, max_residual_tolerance: Radians
) -> Residual:
    """Take one measurement into account.

    Images shortly after each other repeat the same errors. The less time has passed, the less a
    measurement therefore counts, so that 1 and 30 frames a second lead to the same reaction.

    Args:
        residual: Predicted for the moment of the measurement.
        measured: The offset that an image shows.
        since_last: The time since the last measurement; more than 0.
        max_residual_tolerance: How far `measured` may differ from the offset. If it differs
            more, only this much counts.

    Returns:
        A better offset and drift, with smaller uncertainties.

    Raises:
        ValueError: If `since_last` or `max_residual_tolerance` is not positive.
    """
    raise NotImplementedError
