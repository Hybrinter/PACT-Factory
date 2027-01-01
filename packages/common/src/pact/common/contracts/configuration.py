"""The settings that the ground may change during the mission.

Limits that protect the hardware or people are not settings, and neither are facts about how the
payload is built. They are fixed values: config/books/fixed_values.json explains them, and
`pact.common.fixed_values` is part of the software, so no upload can change them (DAT-011).

The values are in config/books/flight_settings.json and nowhere else. Each record refuses values out
of range, so a set that makes no sense cannot exist.
"""

import math
import re
from dataclasses import dataclass

from pact.common.contracts.units import Pixels, Radians, RadiansPerSecond, Seconds, Unitless
from pact.common.fixed_values import IMAGERY_DRIVE_BYTES
from pact.common.settings_file import CardValues


def _require(rule: str, *, holds: bool) -> None:
    """Refuse a record that breaks one of its rules."""
    if not holds:
        raise ValueError(rule)


@dataclass(frozen=True, slots=True, kw_only=True)
class UploadedFile:
    """Which file from the ground to use. It has to arrive before the settings that name it.

    Attributes:
        name: As in the announcement of its transfer.
        sha256: The digest of the whole file, as 64 hexadecimal digits in lower case.
    """

    name: str
    sha256: str

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        _require("an uploaded file needs a name", holds=bool(self.name))
        _require(
            "a digest has 64 digits from 0 to f",
            holds=re.fullmatch("[0-9a-f]{64}", self.sha256) is not None,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelRequirements:
    """What a model has to reach before it may fly.

    Attributes:
        min_plumes_found_share: From 0 to 1.
        max_false_alarm_share: From 0 to 1.
        max_inference_duration: For the slowest image, on the computer that flies.
    """

    min_plumes_found_share: Unitless
    max_false_alarm_share: Unitless
    max_inference_duration: Seconds

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        _require(
            "the share of plumes found lies from 0 to 1",
            holds=0 <= self.min_plumes_found_share <= 1,
        )
        _require(
            "the share of false alarms lies from 0 to 1", holds=0 <= self.max_false_alarm_share <= 1
        )
        _require("the time limit is positive", holds=float(self.max_inference_duration) > 0)


@dataclass(frozen=True, slots=True, kw_only=True)
class Exposure:
    """How one camera takes a frame.

    Attributes:
        exposure_duration: How long the sensor collects light.
        gain_factor: Amplification as a factor, where 1 leaves the signal as it is.
    """

    exposure_duration: Seconds
    gain_factor: Unitless

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        _require("an exposure is positive", holds=float(self.exposure_duration) > 0)
        _require("a gain is positive", holds=self.gain_factor > 0)


@dataclass(frozen=True, slots=True, kw_only=True)
class ImagingSettings:
    """When and how to take images.

    Attributes:
        visible: For the color camera.
        swir: For the short-wave infrared camera.
        search_capture_interval: From one matched pair to the next in search and rewind mode.
        tracking_capture_interval: From one matched pair to the next in tracking mode.
        max_camera_duty_share: The share of time that the cameras may run, from 0 to 1, to limit
            heat.
    """

    visible: Exposure
    swir: Exposure
    search_capture_interval: Seconds
    tracking_capture_interval: Seconds
    max_camera_duty_share: Unitless

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        longest = max(self.visible.exposure_duration, self.swir.exposure_duration)
        shortest = min(self.search_capture_interval, self.tracking_capture_interval)
        _require("an exposure fits between two images", holds=longest <= shortest)
        _require(
            "the largest duty lies above 0 and up to 1", holds=0 < self.max_camera_duty_share <= 1
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class DetectionSettings:
    """What counts as a plume.

    Attributes:
        plume_score_threshold: The lowest model score, from 0 to 1, of a pixel in the plume mask.
        min_plume_pixels: The fewest connected pixels that count.
        tile_overlap_pixels: By how many pixels neighboring tiles overlap.
    """

    plume_score_threshold: Unitless
    min_plume_pixels: int
    tile_overlap_pixels: int

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        _require("the score threshold lies from 0 to 1", holds=0 <= self.plume_score_threshold <= 1)
        _require("a plume has at least 1 pixel", holds=self.min_plume_pixels >= 1)
        _require("tiles overlap by 0 pixels or more", holds=self.tile_overlap_pixels >= 0)


@dataclass(frozen=True, slots=True, kw_only=True)
class TrackingSettings:
    """Where to look, and when to give up on a plume.

    Attributes:
        entry_angle: The off-nadir angle at which the cameras wait for plumes in search mode. Where
            the gimbal has to turn for it depends on the attitude of the station (TRK-027).
        exit_angle: The gimbal angle at which an encounter ends at the latest (TRK-005). If the
            experiment flies level, the gimbal reaches it after the entry angle.
        min_confirmation_delay: How long after the first detection another image can confirm it at
            the earliest, because images shortly after each other repeat the same error.
        max_confirmation_delay: How long after the first detection another image has to confirm it
            (TRK-005).
        max_confirmation_angle: How far from the anchor that image may show the plumes.
        max_plume_gap_duration: How long an image may show no plume before all count as lost.
        min_encounter_separation_duration: How long a plume must have been out of sight to start a
            new encounter when it is found again; at least `max_plume_gap_duration` (TRK-006).
        pointing_request_interval: From one pointing request to the next.
        max_rewind_rate: The highest speed of a rewind; always positive (TRK-010).
        min_rewind_rate: The speed that a rewind keeps even if images smear; positive and at most
            `max_rewind_rate` (TRK-014).
        max_rewind_smear: How far the image of either camera may move during an exposure in a
            rewind, in that camera's own pixels (TRK-013).
        max_motor_overspeed_share: By which share the motor may turn faster than told, from 0 to
            below 1 (TRK-012).
        max_orbit_data_age: The age at which orbit data is reported as too old (TRK-003).
    """

    entry_angle: Radians
    exit_angle: Radians
    min_confirmation_delay: Seconds
    max_confirmation_delay: Seconds
    max_confirmation_angle: Radians
    max_plume_gap_duration: Seconds
    min_encounter_separation_duration: Seconds
    pointing_request_interval: Seconds
    max_rewind_rate: RadiansPerSecond
    min_rewind_rate: RadiansPerSecond
    max_rewind_smear: Pixels
    max_motor_overspeed_share: Unitless
    max_orbit_data_age: Seconds

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        _require(
            "the entry angle lies up to 90 degrees off nadir",
            holds=float(self.entry_angle) <= math.pi / 2,
        )
        _require(
            "the exit angle lies behind the entry angle and up to a gimbal angle of 90 degrees",
            holds=math.pi / 2 - float(self.entry_angle) < float(self.exit_angle) <= math.pi / 2,
        )
        _require(
            "a confirmation has some time",
            holds=0 <= float(self.min_confirmation_delay) < float(self.max_confirmation_delay),
        )
        _require(
            "the distance of a confirmation is positive",
            holds=float(self.max_confirmation_angle) > 0,
        )
        _require("the longest gap is positive", holds=float(self.max_plume_gap_duration) > 0)
        _require(
            "encounters are separated by the longest gap or more",
            holds=self.min_encounter_separation_duration >= self.max_plume_gap_duration,
        )
        _require(
            "the time between requests is positive", holds=float(self.pointing_request_interval) > 0
        )
        _require("a rewind always moves", holds=float(self.min_rewind_rate) > 0)
        _require(
            "the slowest rewind is not faster than the fastest",
            holds=self.min_rewind_rate <= self.max_rewind_rate,
        )
        _require("the largest smear is positive", holds=float(self.max_rewind_smear) > 0)
        _require(
            "the speed error lies from 0 to below 1", holds=0 <= self.max_motor_overspeed_share < 1
        )
        _require(
            "the oldest orbit data has a positive age", holds=float(self.max_orbit_data_age) > 0
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class EstimationSettings:
    """How much `tracking` trusts an image and the orbit's prediction (TRK-008). All are positive.

    Attributes:
        plume_position_noise: One standard deviation of the middle of all plumes in an image.
        noise_correlation_duration: Images less than this apart share the same error, so they count
            as one.
        initial_drift_rate_uncertainty: One standard deviation of the drift at the start of an
            encounter.
        drift_rate_change_uncertainty: One standard deviation of what the drift gains or loses in
            one second. Over a longer time it grows with the square root.
        initial_residual_tolerance: How far a measurement may differ from the estimate and still
            count in full.
        residual_tolerance_growth_rate: By how much more it may differ for each second without a
            fitting image.
        max_residual_tolerance: How far it may differ at most; at least
            `initial_residual_tolerance`.
    """

    plume_position_noise: Pixels
    noise_correlation_duration: Seconds
    initial_drift_rate_uncertainty: RadiansPerSecond
    drift_rate_change_uncertainty: RadiansPerSecond
    initial_residual_tolerance: Radians
    residual_tolerance_growth_rate: RadiansPerSecond
    max_residual_tolerance: Radians

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        amounts = (
            self.plume_position_noise,
            self.noise_correlation_duration,
            self.initial_drift_rate_uncertainty,
            self.drift_rate_change_uncertainty,
            self.initial_residual_tolerance,
            self.residual_tolerance_growth_rate,
        )
        _require("every amount is positive", holds=all(float(amount) > 0 for amount in amounts))
        _require(
            "the largest residual tolerance is at least the first",
            holds=self.max_residual_tolerance >= self.initial_residual_tolerance,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class PointingSettings:
    """How hard `motion` corrects the angle of the gimbal: the weights of its LQR (TRK-009).

    The first three are the weights. Each is the largest amount that is still acceptable, and all
    three count as equally bad. The weight of each is 1 / amount squared. Only their ratios matter:
    with a larger `lqr_rate_correction` or a smaller `lqr_angle_error`, the gimbal corrects faster.

    Attributes:
        lqr_angle_error: Between the requested and the measured angle; always positive.
        lqr_error_duration: How long an error of that size may last; always positive. It sets the
            weight of the integral, which is 1 / (lqr_angle_error x lqr_error_duration) squared.
        lqr_rate_correction: What `motion` adds to the predicted rate; always positive.
        max_rate_correction: What `motion` adds at most, whatever the error; always positive.
        max_integral_rate_correction: How much of that may come from the integral; at most
            `max_rate_correction`.
    """

    lqr_angle_error: Radians
    lqr_error_duration: Seconds
    lqr_rate_correction: RadiansPerSecond
    max_rate_correction: RadiansPerSecond
    max_integral_rate_correction: RadiansPerSecond

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        weights = (
            self.lqr_angle_error,
            self.lqr_error_duration,
            self.lqr_rate_correction,
            self.max_integral_rate_correction,
        )
        _require("every amount is positive", holds=all(float(weight) > 0 for weight in weights))
        _require(
            "the integral is part of the correction",
            holds=self.max_integral_rate_correction <= self.max_rate_correction,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class StorageSettings:
    """What to keep on the imagery drive and what to send down.

    Attributes:
        reserved_drive_bytes: Space that stored images must leave free for work in progress
            (DAT-003). Less than the drive holds, because images are deleted to make this space.
        stored_no_plume_share: The share of stored images without plumes at which a full drive
            stops deleting those first, from 0 to 1 (DAT-005).
        downlinked_no_plume_share: The share of downlinked images to pick from those without
            plumes, from 0 to 1 (DAT-007).
        downlink_quality_weight: How strongly downlink prefers better images. At 0 all are equally
            likely; at 1 the chance grows in proportion to the score (DAT-004).
    """

    reserved_drive_bytes: int
    stored_no_plume_share: Unitless
    downlinked_no_plume_share: Unitless
    downlink_quality_weight: Unitless

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        _require(
            "the reserve is smaller than the drive",
            holds=0 <= self.reserved_drive_bytes < IMAGERY_DRIVE_BYTES,
        )
        _require(
            "the share of stored images without plumes lies from 0 to 1",
            holds=0 <= self.stored_no_plume_share <= 1,
        )
        _require(
            "the share of downlinked images without plumes lies from 0 to 1",
            holds=0 <= self.downlinked_no_plume_share <= 1,
        )
        _require("the preference for quality is 0 or more", holds=self.downlink_quality_weight >= 0)


@dataclass(frozen=True, slots=True, kw_only=True)
class FlightSettings:
    """All settings together. The ground always replaces the whole set, never a part.

    Attributes:
        settings_name: Identifies this set in health reports. Each new set gets a new one.
        model: Looks for plumes. `detection` belongs to it, so both change together.
        calibration: Corrects the images.
        model_requirements: What the model has to reach on board before it is used.
        imaging: For the cameras.
        detection: For the output of the model.
        tracking: For encounters, and for where to look.
        estimation: For what images add to the orbit's prediction.
        pointing: For the way the gimbal gets there.
        storage: For the imagery drive and downlink.
    """

    settings_name: str
    model: UploadedFile
    calibration: UploadedFile
    model_requirements: ModelRequirements
    imaging: ImagingSettings
    detection: DetectionSettings
    tracking: TrackingSettings
    estimation: EstimationSettings
    pointing: PointingSettings
    storage: StorageSettings

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        _require("a set of settings needs a name", holds=bool(self.settings_name))


def _uploaded_file(file: CardValues, place: str) -> UploadedFile:
    """Read which file to use."""
    return UploadedFile(name=file.text(f"{place}.name"), sha256=file.text(f"{place}.sha256"))


def _exposure(file: CardValues, place: str) -> Exposure:
    """Read how one camera takes a frame."""
    return Exposure(
        exposure_duration=file.number(f"{place}.exposure_duration", Seconds),
        gain_factor=file.number(f"{place}.gain_factor", float),
    )


def _imaging(file: CardValues) -> ImagingSettings:
    """Read when and how to take images."""
    return ImagingSettings(
        visible=_exposure(file, "imaging.visible"),
        swir=_exposure(file, "imaging.swir"),
        search_capture_interval=file.number("imaging.search_capture_interval", Seconds),
        tracking_capture_interval=file.number("imaging.tracking_capture_interval", Seconds),
        max_camera_duty_share=file.number("imaging.max_camera_duty_share", float),
    )


def _tracking(file: CardValues) -> TrackingSettings:
    """Read where to look, and when to give up."""
    return TrackingSettings(
        entry_angle=file.number("tracking.entry_angle", Radians),
        exit_angle=file.number("tracking.exit_angle", Radians),
        min_confirmation_delay=file.number("tracking.min_confirmation_delay", Seconds),
        max_confirmation_delay=file.number("tracking.max_confirmation_delay", Seconds),
        max_confirmation_angle=file.number("tracking.max_confirmation_angle", Radians),
        max_plume_gap_duration=file.number("tracking.max_plume_gap_duration", Seconds),
        min_encounter_separation_duration=file.number(
            "tracking.min_encounter_separation_duration", Seconds
        ),
        pointing_request_interval=file.number("tracking.pointing_request_interval", Seconds),
        max_rewind_rate=file.number("tracking.max_rewind_rate", RadiansPerSecond),
        min_rewind_rate=file.number("tracking.min_rewind_rate", RadiansPerSecond),
        max_rewind_smear=file.number("tracking.max_rewind_smear", Pixels),
        max_motor_overspeed_share=file.number("tracking.max_motor_overspeed_share", float),
        max_orbit_data_age=file.number("tracking.max_orbit_data_age", Seconds),
    )


def _estimation(file: CardValues) -> EstimationSettings:
    """Read how much to trust images and prediction."""
    return EstimationSettings(
        plume_position_noise=file.number("estimation.plume_position_noise", Pixels),
        noise_correlation_duration=file.number("estimation.noise_correlation_duration", Seconds),
        initial_drift_rate_uncertainty=file.number(
            "estimation.initial_drift_rate_uncertainty", RadiansPerSecond
        ),
        drift_rate_change_uncertainty=file.number(
            "estimation.drift_rate_change_uncertainty", RadiansPerSecond
        ),
        initial_residual_tolerance=file.number("estimation.initial_residual_tolerance", Radians),
        residual_tolerance_growth_rate=file.number(
            "estimation.residual_tolerance_growth_rate", RadiansPerSecond
        ),
        max_residual_tolerance=file.number("estimation.max_residual_tolerance", Radians),
    )


def _pointing(file: CardValues) -> PointingSettings:
    """Read how hard to correct the angle."""
    return PointingSettings(
        lqr_angle_error=file.number("pointing.lqr_angle_error", Radians),
        lqr_error_duration=file.number("pointing.lqr_error_duration", Seconds),
        lqr_rate_correction=file.number("pointing.lqr_rate_correction", RadiansPerSecond),
        max_rate_correction=file.number("pointing.max_rate_correction", RadiansPerSecond),
        max_integral_rate_correction=file.number(
            "pointing.max_integral_rate_correction", RadiansPerSecond
        ),
    )


def read_flight_settings(file: CardValues) -> FlightSettings:
    """Read a whole set of settings. `read_card` and `make_card` call this.

    Args:
        file: The values of a card. Afterwards nothing in it should be left unread.

    Returns:
        Settings that are complete and within the ranges described in this module.

    Raises:
        ValueError: If a setting is missing or out of range.
    """
    return FlightSettings(
        settings_name=file.text("settings_name"),
        model=_uploaded_file(file, "model"),
        calibration=_uploaded_file(file, "calibration"),
        model_requirements=ModelRequirements(
            min_plumes_found_share=file.number("model_requirements.min_plumes_found_share", float),
            max_false_alarm_share=file.number("model_requirements.max_false_alarm_share", float),
            max_inference_duration=file.number(
                "model_requirements.max_inference_duration", Seconds
            ),
        ),
        imaging=_imaging(file),
        detection=DetectionSettings(
            plume_score_threshold=file.number("detection.plume_score_threshold", float),
            min_plume_pixels=file.whole("detection.min_plume_pixels"),
            tile_overlap_pixels=file.whole("detection.tile_overlap_pixels"),
        ),
        tracking=_tracking(file),
        estimation=_estimation(file),
        pointing=_pointing(file),
        storage=StorageSettings(
            reserved_drive_bytes=file.whole("storage.reserved_drive_bytes"),
            stored_no_plume_share=file.number("storage.stored_no_plume_share", float),
            downlinked_no_plume_share=file.number("storage.downlinked_no_plume_share", float),
            downlink_quality_weight=file.number("storage.downlink_quality_weight", float),
        ),
    )
