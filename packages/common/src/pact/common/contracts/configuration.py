"""The settings that the ground may change during the mission.

Limits that protect the hardware or people are not settings. They stay in the flight code, where
only a reviewed change can alter them: the range and speed of the gimbal, and the time without
contact after which the payload enters safe mode (SAF-007).

The values are in config/flight.toml and nowhere else. Each record refuses values out of range, so a
set that makes no sense cannot exist.
"""

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass

from pact.common.contracts.units import Pixels, Radians, RadiansPerSecond, Seconds, Unitless
from pact.common.settings_file import SettingsFile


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
class Requirements:
    """What a model has to reach before it may fly.

    Attributes:
        least_plumes_found: From 0 to 1.
        most_false_alarms: From 0 to 1.
        time_limit: For the slowest image, on the computer that flies.
    """

    least_plumes_found: Unitless
    most_false_alarms: Unitless
    time_limit: Seconds

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        _require(
            "the share of plumes found lies from 0 to 1", holds=0 <= self.least_plumes_found <= 1
        )
        _require(
            "the share of false alarms lies from 0 to 1", holds=0 <= self.most_false_alarms <= 1
        )
        _require("the time limit is positive", holds=float(self.time_limit) > 0)


@dataclass(frozen=True, slots=True, kw_only=True)
class Exposure:
    """How one camera takes a frame.

    Attributes:
        duration: How long the sensor collects light.
        gain: Amplification as a factor, where 1 leaves the signal as it is.
    """

    duration: Seconds
    gain: Unitless

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        _require("an exposure is positive", holds=float(self.duration) > 0)
        _require("a gain is positive", holds=self.gain > 0)


@dataclass(frozen=True, slots=True, kw_only=True)
class ImagingSettings:
    """When and how to take images.

    Attributes:
        visible: For the color camera.
        swir: For the short-wave infrared camera.
        search_interval: From one matched pair to the next in search and rewind mode.
        tracking_interval: From one matched pair to the next in tracking mode.
        largest_duty: The share of time that the cameras may run, from 0 to 1, to limit heat.
    """

    visible: Exposure
    swir: Exposure
    search_interval: Seconds
    tracking_interval: Seconds
    largest_duty: Unitless

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        longest = max(self.visible.duration, self.swir.duration)
        shortest = min(self.search_interval, self.tracking_interval)
        _require("an exposure fits between two images", holds=longest <= shortest)
        _require("the largest duty lies above 0 and up to 1", holds=0 < self.largest_duty <= 1)


@dataclass(frozen=True, slots=True, kw_only=True)
class DetectionSettings:
    """What counts as a plume.

    Attributes:
        score_threshold: The lowest model score, from 0 to 1, of a pixel in the plume mask.
        smallest_plume: The fewest connected pixels that count.
        tile_overlap: By how many pixels neighboring tiles overlap.
    """

    score_threshold: Unitless
    smallest_plume: int
    tile_overlap: int

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        _require("the score threshold lies from 0 to 1", holds=0 <= self.score_threshold <= 1)
        _require("a plume has at least 1 pixel", holds=self.smallest_plume >= 1)
        _require("tiles overlap by 0 pixels or more", holds=self.tile_overlap >= 0)


@dataclass(frozen=True, slots=True, kw_only=True)
class TrackingSettings:
    """Where to look, and when to give up on a plume.

    Attributes:
        entry_angle: The off-nadir angle at which the gimbal waits for plumes in search mode.
        exit_angle: The off-nadir angle at which an encounter ends at the latest; below
            `entry_angle` (TRK-005).
        earliest_confirmation: How long after the first detection another image can confirm it at
            the earliest, because images shortly after each other repeat the same error.
        confirmation_time: How long after the first detection another image has to confirm it
            (TRK-005).
        confirmation_distance: How far from the anchor that image may show the plumes.
        longest_gap: How long an image may show no plume before all count as lost.
        encounter_separation: How long a plume must have been out of sight to start a new encounter
            when it is found again; at least `longest_gap` (TRK-006).
        request_interval: From one pointing request to the next.
        fastest_rewind: The highest speed of a rewind; always positive (TRK-010).
        slowest_rewind: The speed that a rewind keeps even if images smear; positive and at most
            `fastest_rewind` (TRK-014).
        largest_smear: How far the image of either camera may move during an exposure in a rewind,
            in that camera's own pixels (TRK-013).
        speed_error: By which share the motor may turn faster than told, from 0 to below 1
            (TRK-012).
        oldest_orbit_data: The age at which orbit data is reported as too old (TRK-003).
    """

    entry_angle: Radians
    exit_angle: Radians
    earliest_confirmation: Seconds
    confirmation_time: Seconds
    confirmation_distance: Radians
    longest_gap: Seconds
    encounter_separation: Seconds
    request_interval: Seconds
    fastest_rewind: RadiansPerSecond
    slowest_rewind: RadiansPerSecond
    largest_smear: Pixels
    speed_error: Unitless
    oldest_orbit_data: Seconds

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        _require(
            "the exit angle lies from nadir to below the entry angle",
            holds=0 <= float(self.exit_angle) < float(self.entry_angle),
        )
        _require("the entry angle lies up to ram", holds=float(self.entry_angle) <= math.pi / 2)
        _require(
            "a confirmation has some time",
            holds=0 <= float(self.earliest_confirmation) < float(self.confirmation_time),
        )
        _require(
            "the distance of a confirmation is positive",
            holds=float(self.confirmation_distance) > 0,
        )
        _require("the longest gap is positive", holds=float(self.longest_gap) > 0)
        _require(
            "encounters are separated by the longest gap or more",
            holds=self.encounter_separation >= self.longest_gap,
        )
        _require("the time between requests is positive", holds=float(self.request_interval) > 0)
        _require("a rewind always moves", holds=float(self.slowest_rewind) > 0)
        _require(
            "the slowest rewind is not faster than the fastest",
            holds=self.slowest_rewind <= self.fastest_rewind,
        )
        _require("the largest smear is positive", holds=float(self.largest_smear) > 0)
        _require("the speed error lies from 0 to below 1", holds=0 <= self.speed_error < 1)
        _require(
            "the oldest orbit data has a positive age", holds=float(self.oldest_orbit_data) > 0
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class EstimationSettings:
    """How much `tracking` trusts an image and the orbit's prediction (TRK-008). All are positive.

    Attributes:
        position_noise: One standard deviation of the middle of all plumes in an image.
        noise_memory: Images less than this apart share the same error, so they count as one.
        first_drift: One standard deviation of the drift at the start of an encounter.
        drift_change: One standard deviation of what the drift gains or loses in one second. Over a
            longer time it grows with the square root.
        first_surprise: How far a measurement may differ from the estimate and still count in full.
        surprise_growth: By how much more it may differ for each second without a fitting image.
        largest_surprise: How far it may differ at most; at least `first_surprise`.
    """

    position_noise: Pixels
    noise_memory: Seconds
    first_drift: RadiansPerSecond
    drift_change: RadiansPerSecond
    first_surprise: Radians
    surprise_growth: RadiansPerSecond
    largest_surprise: Radians

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        amounts = (
            self.position_noise,
            self.noise_memory,
            self.first_drift,
            self.drift_change,
            self.first_surprise,
            self.surprise_growth,
        )
        _require("every amount is positive", holds=all(float(amount) > 0 for amount in amounts))
        _require(
            "the largest surprise is at least the first",
            holds=self.largest_surprise >= self.first_surprise,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class PointingSettings:
    """How hard `motion` corrects the angle of the gimbal: the weights of its LQR (TRK-009).

    The first three are the weights. Each is the largest amount that is still acceptable, and all
    three count as equally bad. The weight of each is 1 / amount squared. Only their ratios matter:
    with a larger `correction` or a smaller `error`, the gimbal corrects faster.

    Attributes:
        error: Between the requested and the measured angle; always positive.
        error_duration: How long an error of that size may last; always positive. It sets the weight
            of the integral, which is 1 / (error x error_duration) squared.
        correction: What `motion` adds to the predicted rate; always positive.
        largest_correction: What `motion` adds at most, whatever the error; always positive.
        largest_integral: How much of that may come from the integral; at most
            `largest_correction`.
    """

    error: Radians
    error_duration: Seconds
    correction: RadiansPerSecond
    largest_correction: RadiansPerSecond
    largest_integral: RadiansPerSecond

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        weights = (self.error, self.error_duration, self.correction, self.largest_integral)
        _require("every amount is positive", holds=all(float(weight) > 0 for weight in weights))
        _require(
            "the integral is part of the correction",
            holds=self.largest_integral <= self.largest_correction,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class StorageSettings:
    """What to keep on the imagery drive and what to send down.

    Attributes:
        drive_bytes: The size of the imagery drive (HAR-002).
        reserved_bytes: Space that stored images must leave free for work in progress (DAT-003).
            Less than the drive holds, because images are deleted to make this space.
        stored_without_plumes: The share of stored images without plumes at which a full drive
            stops deleting those first, from 0 to 1 (DAT-005).
        downlinked_without_plumes: The share of downlinked images to pick from those without
            plumes, from 0 to 1 (DAT-007).
        quality_preference: How strongly downlink prefers better images. At 0 all are equally
            likely; at 1 the chance grows in proportion to the score (DAT-004).
    """

    drive_bytes: int
    reserved_bytes: int
    stored_without_plumes: Unitless
    downlinked_without_plumes: Unitless
    quality_preference: Unitless

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        _require(
            "the reserve is smaller than the drive",
            holds=0 <= self.reserved_bytes < self.drive_bytes,
        )
        _require(
            "the share of stored images without plumes lies from 0 to 1",
            holds=0 <= self.stored_without_plumes <= 1,
        )
        _require(
            "the share of downlinked images without plumes lies from 0 to 1",
            holds=0 <= self.downlinked_without_plumes <= 1,
        )
        _require("the preference for quality is 0 or more", holds=self.quality_preference >= 0)


@dataclass(frozen=True, slots=True, kw_only=True)
class Configuration:
    """All settings together. The ground always replaces the whole set, never a part.

    Attributes:
        name: Identifies this set in health reports. Each new set gets a new one.
        model: Looks for plumes. `detection` belongs to it, so both change together.
        calibration: Corrects the images.
        requirements: What the model has to reach on board before it is used.
        imaging: For the cameras.
        detection: For the output of the model.
        tracking: For encounters, and for where to look.
        estimation: For what images add to the orbit's prediction.
        pointing: For the way the gimbal gets there.
        storage: For the imagery drive and downlink.
    """

    name: str
    model: UploadedFile
    calibration: UploadedFile
    requirements: Requirements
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
        _require("a set of settings needs a name", holds=bool(self.name))


def _uploaded_file(file: SettingsFile, place: str) -> UploadedFile:
    """Read which file to use."""
    return UploadedFile(name=file.text(f"{place}.name"), sha256=file.text(f"{place}.sha256"))


def _exposure(file: SettingsFile, place: str) -> Exposure:
    """Read how one camera takes a frame."""
    return Exposure(
        duration=file.number(f"{place}.duration_s", Seconds),
        gain=file.number(f"{place}.gain", float),
    )


def _imaging(file: SettingsFile) -> ImagingSettings:
    """Read when and how to take images."""
    return ImagingSettings(
        visible=_exposure(file, "imaging.visible"),
        swir=_exposure(file, "imaging.swir"),
        search_interval=file.number("imaging.search_interval_s", Seconds),
        tracking_interval=file.number("imaging.tracking_interval_s", Seconds),
        largest_duty=file.number("imaging.largest_duty", float),
    )


def _tracking(file: SettingsFile) -> TrackingSettings:
    """Read where to look, and when to give up."""
    return TrackingSettings(
        entry_angle=file.number("tracking.entry_angle_deg", Radians),
        exit_angle=file.number("tracking.exit_angle_deg", Radians),
        earliest_confirmation=file.number("tracking.earliest_confirmation_s", Seconds),
        confirmation_time=file.number("tracking.confirmation_time_s", Seconds),
        confirmation_distance=file.number("tracking.confirmation_distance_rad", Radians),
        longest_gap=file.number("tracking.longest_gap_s", Seconds),
        encounter_separation=file.number("tracking.encounter_separation_s", Seconds),
        request_interval=file.number("tracking.request_interval_s", Seconds),
        fastest_rewind=file.number("tracking.fastest_rewind_deg_per_s", RadiansPerSecond),
        slowest_rewind=file.number("tracking.slowest_rewind_deg_per_s", RadiansPerSecond),
        largest_smear=file.number("tracking.largest_smear_px", Pixels),
        speed_error=file.number("tracking.speed_error", float),
        oldest_orbit_data=file.number("tracking.oldest_orbit_data_s", Seconds),
    )


def _estimation(file: SettingsFile) -> EstimationSettings:
    """Read how much to trust images and prediction."""
    return EstimationSettings(
        position_noise=file.number("estimation.position_noise_px", Pixels),
        noise_memory=file.number("estimation.noise_memory_s", Seconds),
        first_drift=file.number("estimation.first_drift_rad_per_s", RadiansPerSecond),
        drift_change=file.number("estimation.drift_change_rad_per_s", RadiansPerSecond),
        first_surprise=file.number("estimation.first_surprise_rad", Radians),
        surprise_growth=file.number("estimation.surprise_growth_rad_per_s", RadiansPerSecond),
        largest_surprise=file.number("estimation.largest_surprise_rad", Radians),
    )


def _pointing(file: SettingsFile) -> PointingSettings:
    """Read how hard to correct the angle."""
    return PointingSettings(
        error=file.number("pointing.error_rad", Radians),
        error_duration=file.number("pointing.error_duration_s", Seconds),
        correction=file.number("pointing.correction_rad_per_s", RadiansPerSecond),
        largest_correction=file.number("pointing.largest_correction_rad_per_s", RadiansPerSecond),
        largest_integral=file.number("pointing.largest_integral_rad_per_s", RadiansPerSecond),
    )


def read_configuration(tables: Mapping[str, object], *, allow_assumed: bool) -> Configuration:
    """Read a whole set of settings. This works alike for config/flight.toml and for its JSON form.

    Args:
        tables: What `tomllib` or `json` made of the file.
        allow_assumed: Whether guesses will do, as on the bench. Never for flight.

    Returns:
        Settings that are complete and within the ranges described in this module.

    Raises:
        ValueError: If a setting is missing, unknown, undecided or out of range.
    """
    file = SettingsFile(tables, allow_assumed=allow_assumed)
    configuration = Configuration(
        name=file.text("name"),
        model=_uploaded_file(file, "model"),
        calibration=_uploaded_file(file, "calibration"),
        requirements=Requirements(
            least_plumes_found=file.number("requirements.least_plumes_found", float),
            most_false_alarms=file.number("requirements.most_false_alarms", float),
            time_limit=file.number("requirements.time_limit_s", Seconds),
        ),
        imaging=_imaging(file),
        detection=DetectionSettings(
            score_threshold=file.number("detection.score_threshold", float),
            smallest_plume=file.whole("detection.smallest_plume_px"),
            tile_overlap=file.whole("detection.tile_overlap_px"),
        ),
        tracking=_tracking(file),
        estimation=_estimation(file),
        pointing=_pointing(file),
        storage=StorageSettings(
            drive_bytes=file.whole("storage.drive_bytes"),
            reserved_bytes=file.whole("storage.reserved_bytes"),
            stored_without_plumes=file.number("storage.stored_without_plumes", float),
            downlinked_without_plumes=file.number("storage.downlinked_without_plumes", float),
            quality_preference=file.number("storage.quality_preference", float),
        ),
    )
    file.finish()
    return configuration
