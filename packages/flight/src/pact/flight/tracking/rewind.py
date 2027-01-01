"""Choosing how fast to rewind, so that the images taken on the way stay sharp (TRK-010).

The smear of an image follows from what is known before it is taken, so nothing here reacts to smear
that has already happened (TRK-012).
"""

from dataclasses import dataclass

from pact.common.contracts.configuration import Exposure, TrackingSettings
from pact.common.contracts.messages import PointingRequest
from pact.common.contracts.units import Pixels, Radians, RadiansPerSecond, Seconds
from pact.common.imaging.align import Alignment
from pact.flight.tracking.geometry import View


@dataclass(frozen=True, slots=True, kw_only=True)
class PlannedFrame:
    """What decides how much the next frame of one camera smears.

    Attributes:
        exposure: How long the sensor will collect light.
        focal_length: The distance from lens to sensor, measured in this camera's own pixels.
    """

    exposure: Seconds
    focal_length: Pixels


def plan_frames(
    visible: Exposure, swir: Exposure, view: View, alignment: Alignment
) -> tuple[PlannedFrame, PlannedFrame]:
    """Describe the next matched pair, each frame in the pixels of its own camera (TRK-013).

    Args:
        visible: With which the color camera will take it.
        swir: With which the short-wave infrared camera will take it.
        view: Of the aligned image, which has the pixels of the visible camera.
        alignment: Tells how much wider the pixels of the SWIR camera are.

    Returns:
        The visible frame, then the SWIR frame.
    """
    return (
        PlannedFrame(exposure=visible.exposure_duration, focal_length=view.focal_length),
        PlannedFrame(
            exposure=swir.exposure_duration, focal_length=view.focal_length * alignment.scale
        ),
    )


def expected_smear(
    rate: RadiansPerSecond, ground_rate: RadiansPerSecond, frame: PlannedFrame
) -> Pixels:
    """Compute how far the ground moves across the image during an exposure.

    Args:
        rate: How fast the gimbal turns; positive turns away from the stow.
        ground_rate: How fast the ground in the middle of the image passes, from `rate_towards`.
            It is positive. A rewind turns against it, and following the ground cancels it.
        frame: The one in question.

    Returns:
        A distance along the track in the camera's own pixels, never negative.
    """
    return frame.focal_length * float(abs(rate - ground_rate) * frame.exposure)


def rewind_rate(
    ground_rate: RadiansPerSecond, frames: tuple[PlannedFrame, ...], settings: TrackingSettings
) -> RadiansPerSecond:
    """Find the fastest turn back at which the next frames stay sharp enough.

    Args:
        ground_rate: As for `expected_smear`, at the present angle. It gets slower on the way, so
            the result stays safe until the next call.
        frames: Those that the cameras take next, from `plan_frames`.
        settings: The two speeds of a rewind, the largest smear and the error of the motor.

    Returns:
        A negative rate, as a rewind turns towards the stow. Its speed lies from `min_rewind_rate`
        to `max_rewind_rate`. In between, no frame smears by more than `max_rewind_smear`, even if
        the motor turns faster than told by `max_motor_overspeed_share`. At `min_rewind_rate` frames
        may smear more (TRK-014).

    Raises:
        ValueError: If there is no frame, or one has no positive exposure and focal length.
    """
    if not frames or not all(
        float(frame.exposure) > 0 and float(frame.focal_length) > 0 for frame in frames
    ):
        raise ValueError(f"cannot tell how much these frames would smear: {frames}")
    sharp = min(
        Radians(settings.max_rewind_smear / frame.focal_length) / frame.exposure for frame in frames
    )
    allowed = (sharp - ground_rate) / (1 + settings.max_motor_overspeed_share)
    return -min(max(allowed, settings.min_rewind_rate), settings.max_rewind_rate)


def rewind_request(
    gimbal_angle: Radians,
    measured_at_uptime: Seconds,
    rate: RadiansPerSecond,
    lifetime: Seconds,
) -> PointingRequest:
    """Ask `motion` to go on from where the gimbal is. This is due about five times a second.

    A request for the entry angle, or for where the gimbal should be by now, would make `motion`
    hurry to catch up, and the images would smear.

    Args:
        gimbal_angle: As the encoder measured it.
        measured_at_uptime: When it did.
        rate: From `rewind_rate`.
        lifetime: How long after the measurement the request still counts.

    Returns:
        A request that starts at the measured angle and moves towards the stow. It does not know
        where the rewind ends: at the entry angle, search mode takes over.
    """
    return PointingRequest(
        gimbal_angle=gimbal_angle,
        rate=rate,
        valid_at_uptime=measured_at_uptime,
        expires_at_uptime=measured_at_uptime + lifetime,
    )
