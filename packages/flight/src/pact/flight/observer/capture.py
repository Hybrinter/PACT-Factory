"""When to take a matched pair, and everything that happens to it until it is saved."""

from dataclasses import dataclass

from pact.common.contracts.configuration import DetectionSettings, ImagingSettings
from pact.common.contracts.images import ImageRecord, MatchedPair
from pact.common.contracts.messages import MotionReport
from pact.common.contracts.units import Radians, Seconds, Unitless
from pact.common.imaging.calibrate import Calibration
from pact.common.vision.model import Model
from pact.flight.observer.activity import Activity


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Examiner:
    """Everything needed to judge an image. It is replaced as a whole when one part changes.

    Attributes:
        calibration: For both cameras.
        model: Loaded, and approved for flight.
        settings: What counts as a plume.
    """

    calibration: Calibration
    model: Model
    settings: DetectionSettings


def pair_due(
    activity: Activity, since_last: Seconds, duty: Unitless, settings: ImagingSettings
) -> bool:
    """Decide whether to take a matched pair now.

    Args:
        activity: The present stage; none are taken while `RESTING`, but some while `REWINDING`.
        since_last: The time since the last pair.
        duty: The share of recent time that the cameras were running, from 0 to 1.
        settings: The intervals, and the largest duty allowed for heat.

    Returns:
        True once the interval of this stage has passed, unless the cameras need to cool.
    """
    raise NotImplementedError


def angle_during(reports: tuple[MotionReport, ...], taken_at_uptime: Seconds) -> Radians | None:
    """Find out where the gimbal pointed during an exposure.

    Args:
        reports: Recent ones, oldest first.
        taken_at_uptime: The middle of the exposure, since the computer started.

    Returns:
        The off-nadir angle between the two nearest reports, or nothing if there is no report on
        each side or one of them has no angle.
    """
    raise NotImplementedError


def examine(
    pair: MatchedPair,
    examiner: Examiner,
    *,
    image_id: str,
    encounter_id: str | None,
    off_nadir_angle: Radians | None,
) -> ImageRecord:
    """Calibrate and align a pair, judge its quality and look for plumes.

    Args:
        pair: As the cameras delivered it.
        examiner: What to judge it with.
        image_id: One that no other pair has had.
        encounter_id: The encounter under way, or nothing while searching and rewinding.
        off_nadir_angle: From `angle_during`.

    Returns:
        What was found. An image without plumes gets a record as well.

    Raises:
        ValueError: If the calibration or the model does not fit the frames.
        RuntimeError: If the library that runs the model fails.
    """
    raise NotImplementedError
