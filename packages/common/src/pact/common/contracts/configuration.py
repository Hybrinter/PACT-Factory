"""The settings that the ground may change during the mission.

Limits that protect the hardware or people are not settings. They stay in the flight code, where
only a reviewed change can alter them: the range and speed of the gimbal, and the time without
contact after which the payload enters safe mode (SAF-007).
"""

from dataclasses import dataclass

from pact.common.contracts.units import Pixels, Radians, RadiansPerSecond, Seconds, Unitless


@dataclass(frozen=True, slots=True, kw_only=True)
class Exposure:
    """How one camera takes a frame.

    Attributes:
        duration: How long the sensor collects light.
        gain: Amplification as a factor, where 1 leaves the signal as it is.
    """

    duration: Seconds
    gain: Unitless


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


@dataclass(frozen=True, slots=True, kw_only=True)
class TrackingSettings:
    """Where to look, and when to give up on a plume.

    Attributes:
        entry_angle: The off-nadir angle at which the gimbal waits for plumes in search mode.
        exit_angle: The off-nadir angle at which an encounter ends at the latest; below
            `entry_angle` (TRK-005).
        confirmation_time: How long after the first detection another image has to confirm it
            (TRK-005).
        longest_gap: How long an image may show no plume before all count as lost.
        encounter_separation: How long a plume must have been out of sight to start a new encounter
            when it is found again; at least `longest_gap` (TRK-006).
        fastest_rewind: The highest speed of a rewind; always positive (TRK-010).
        slowest_rewind: The speed that a rewind keeps even if images smear; positive and at most
            `fastest_rewind` (TRK-014).
        largest_smear: How far the image of either camera may move during an exposure in a rewind,
            in that camera's own pixels (TRK-013).
        oldest_orbit_data: The age at which orbit data is reported as too old (TRK-003).
    """

    entry_angle: Radians
    exit_angle: Radians
    confirmation_time: Seconds
    longest_gap: Seconds
    encounter_separation: Seconds
    fastest_rewind: RadiansPerSecond
    slowest_rewind: RadiansPerSecond
    largest_smear: Pixels
    oldest_orbit_data: Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class StorageSettings:
    """What to keep on the imagery drive and what to send down.

    Attributes:
        reserved_bytes: Space that stored images must leave free for work in progress (DAT-003).
        stored_without_plumes: The share of stored images without plumes at which a full drive
            stops deleting those first, from 0 to 1 (DAT-005).
        downlinked_without_plumes: The share of downlinked images to pick from those without
            plumes, from 0 to 1 (DAT-007).
        quality_preference: How strongly downlink prefers better images. At 0 all are equally
            likely; at 1 the chance grows in proportion to the score (DAT-004).
    """

    reserved_bytes: int
    stored_without_plumes: Unitless
    downlinked_without_plumes: Unitless
    quality_preference: Unitless


@dataclass(frozen=True, slots=True, kw_only=True)
class Configuration:
    """All settings together. The ground always replaces the whole set, never a part.

    Attributes:
        name: Identifies this set in health reports. Each new set gets a new one.
        imaging: For the cameras.
        detection: For the output of the model.
        tracking: For the gimbal and encounters.
        storage: For the imagery drive and downlink.
    """

    name: str
    imaging: ImagingSettings
    detection: DetectionSettings
    tracking: TrackingSettings
    storage: StorageSettings


def read_configuration(data: bytes) -> Configuration:
    """Read a set of settings from a JSON file and check every range.

    Args:
        data: The content of the file, in UTF-8.

    Returns:
        Settings that are complete and within the ranges described in this module.

    Raises:
        ValueError: If a setting is missing, unknown or out of range.
    """
    raise NotImplementedError


def write_configuration(configuration: Configuration) -> bytes:
    """Write settings so that `read_configuration` gives back an equal set.

    Args:
        configuration: Any complete set.

    Returns:
        JSON in UTF-8, with sorted keys, so that equal sets give equal files.
    """
    raise NotImplementedError
