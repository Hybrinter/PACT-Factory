"""What there is to see on the ground, and where it appears in an image."""

from dataclasses import dataclass

from pact.bench.world.orbit import ExperimentState
from pact.common.contracts.orbit import Position
from pact.common.contracts.units import Meters, Pixels, Radians, Seconds, Unitless


@dataclass(frozen=True, slots=True, kw_only=True)
class TruePlume:
    """A plume that really exists.

    Attributes:
        source: Where it leaves the ground.
        starts_at: When it appears, in true UTC.
        ends_at: When it is gone.
        length: From its source downwind.
        heading: The direction that it drifts to, clockwise from north.
        contrast: How much it differs from the ground behind it; 0 is invisible.
    """

    source: Position
    starts_at: Seconds
    ends_at: Seconds
    length: Meters
    heading: Radians
    contrast: Unitless


@dataclass(frozen=True, slots=True, kw_only=True)
class Scene:
    """The whole simulated ground.

    Attributes:
        plumes: All that appear at some time.
        cloud_cover: The share of the ground hidden by clouds, from 0 to 1.
        seed: Decides the look of the ground and the clouds.
    """

    plumes: tuple[TruePlume, ...]
    cloud_cover: Unitless
    seed: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Optics:
    """One simulated camera, as a pinhole.

    Attributes:
        height: Rows of the sensor; they run along the track.
        width: Columns of the sensor; they run across the track.
        focal_length: From lens to sensor, measured in pixels.
    """

    height: int
    width: int
    focal_length: Pixels


def appears_at(
    place: Position, experiment: ExperimentState, off_nadir_angle: Radians, optics: Optics
) -> tuple[Pixels, Pixels] | None:
    """Find where a place shows up in an image, by geometry that flight does not share (SIM-001).

    Args:
        place: On the ground.
        experiment: Its true state at the exposure, mount included.
        off_nadir_angle: The true angle of the gimbal, from the experiment's own down.
        optics: Of the camera in question.

    Returns:
        The row and column, or nothing if the place is outside the image or behind the horizon.
    """
    raise NotImplementedError
