"""What there is to see, and the truth about it, which is for judges and labels only."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from pact.bench.world.orbit import ExperimentState
from pact.common.contracts.images import Band
from pact.common.contracts.orbit import Position
from pact.common.contracts.units import Pixels, Radians

type ImagePlaces = NDArray[np.float32]
type Light = NDArray[np.float32]
type OpticalDepth = NDArray[np.float32]


class Emission(StrEnum):
    """What a plume consists of. One source can emit several."""

    STEAM = "steam"
    SMOKE = "smoke"
    DUST = "dust"


class Origin(StrEnum):
    """Where a plume comes from. Only `INDUSTRY` counts for TRK-001; others are listed apart."""

    INDUSTRY = "industry"
    WILDFIRE = "wildfire"
    SHIP = "ship"
    AIRCRAFT = "aircraft"


@dataclass(frozen=True, slots=True, kw_only=True)
class TruePlume:
    """A plume that really exists. Its shape follows from the weather (SIM-016).

    Attributes:
        name: Never used twice in a scene.
        source: Where it starts, such as the top of a stack.
        origin: What kind of place that is.
        emissions: What it consists of, each at most once.
    """

    name: str
    source: Position
    origin: Origin
    emissions: tuple[Emission, ...]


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


@dataclass(frozen=True, slots=True, kw_only=True)
class TrueView:
    """From where and in which direction a camera looks at one moment.

    Attributes:
        experiment: Its true state, mount included. This also says when.
        gimbal_angle: The true one, which counts from the experiment's own front.
        optics: Of the camera in question.
    """

    experiment: ExperimentState
    gimbal_angle: Radians
    optics: Optics


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PlumeTruth:
    """One plume as it lies in one view.

    Attributes:
        plume: Which one.
        depth: How much of it each line of sight crosses, 0 where it crosses none. The light that
            gets straight through falls by a factor of e for each 1. It holds for the middle of the
            camera's range of light.
        cloud_depth: The same for the clouds in front of it.
    """

    plume: TruePlume
    depth: OpticalDepth
    cloud_depth: OpticalDepth


class UnpreparedGroundError(Exception):
    """A camera looked at land that the library does not hold. The run ends with it (SIM-015)."""


class Scene(ABC):
    """The simulated Earth below the station. It delivers light, not images (SIM-004)."""

    @abstractmethod
    def light(self, view: TrueView, band: Band, rows: ImagePlaces, columns: ImagePlaces) -> Light:
        """Compute the finished light that arrives from some directions.

        Blur, smear, color filters and noise belong to the cameras. They average this light, because
        averaging anything earlier makes the edges of a plume wrong.

        Args:
            view: From where, when and in which direction.
            band: The camera in question, which decides the narrow bands of light.
            rows: Where in the image, also between pixels; whole numbers are the middle of a pixel.
            columns: The same shape as `rows`.

        Returns:
            Watts per square meter, steradian and micrometer. The shape is that of `rows`, with the
            narrow bands as one more axis at the end, from short to long waves.

        Raises:
            UnpreparedGroundError: If a direction meets land that is not prepared.
        """

    @abstractmethod
    def truth(
        self, view: TrueView, band: Band, rows: ImagePlaces, columns: ImagePlaces
    ) -> tuple[PlumeTruth, ...]:
        """Tell which plumes are in view, and what hides them. It needs no prepared ground.

        Args:
            view: From where, when and in which direction.
            band: The camera in question.
            rows: Where in the image, as for `light`.
            columns: The same shape as `rows`.

        Returns:
            Every plume that at least one line of sight crosses, hidden or not.
        """

    @abstractmethod
    def without(self, plume: str) -> "Scene":
        """Take one plume out of view, to see what it changes in an image (SIM-020).

        Args:
            plume: Its name.

        Returns:
            The same scene otherwise. The shadow of the plume stays, so that a mark on it does not
            count. Where the plume is not in view or completely hidden, the light is exactly the
            same.

        Raises:
            KeyError: If the scene has no such plume.
        """


def appears_at(place: Position, view: TrueView) -> tuple[Pixels, Pixels] | None:
    """Find where a place shows up in an image, by geometry that flight does not share (SIM-001).

    Args:
        place: On the ground or above it.
        view: From where and in which direction.

    Returns:
        The row and column, or nothing if the place is outside the image or behind the horizon.
    """
    raise NotImplementedError
