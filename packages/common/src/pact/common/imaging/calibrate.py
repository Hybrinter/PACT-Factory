"""Removing what the camera adds, so that equal light gives equal values in every pixel."""

from dataclasses import dataclass

from pact.common.contracts.images import Band, Frame, ImagePixels, PixelMask
from pact.common.contracts.units import Celsius
from pact.common.imaging.align import Alignment


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Correction:
    """The measured faults of one camera. All arrays have the shape of its frames.

    Attributes:
        band: The camera it was measured on.
        dark: Counts per second of exposure without any light, at gain 1.
        offset: Counts at the shortest exposure without any light.
        sensitivity: The response of each pixel divided by the mean response; about 1.
        broken: Which pixels to replace by their neighbors.
        measured_at_temperature: The sensor's reading at the time. `dark` depends on it.
    """

    band: Band
    dark: ImagePixels
    offset: ImagePixels
    sensitivity: ImagePixels
    broken: PixelMask
    measured_at_temperature: Celsius


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Calibration:
    """Everything measured about the cameras. It is always replaced as a whole.

    Attributes:
        name: As in the announcement of its transfer.
        visible: For the color camera.
        swir: For the short-wave infrared camera.
        alignment: How the two sit relative to each other.
    """

    name: str
    visible: Correction
    swir: Correction
    alignment: Alignment


def read_calibration(data: bytes) -> Calibration:
    """Read the measurements of both cameras from their file.

    Args:
        data: The whole content of the file.

    Returns:
        Corrections whose arrays agree in shape, with a sensitivity above 0 everywhere.

    Raises:
        ValueError: If the file is damaged or the arrays do not fit together.
    """
    raise NotImplementedError


def calibrate(frame: Frame, correction: Correction) -> ImagePixels:
    """Correct a frame and separate its colors.

    Args:
        frame: As the camera delivered it.
        correction: For the same camera.

    Returns:
        Brightness by row, column and channel, in counts per second at gain 1. The channels are
        red, green and blue for the visible camera, and a single one for SWIR.

    Raises:
        ValueError: If the correction is for the other camera or another frame size.
    """
    raise NotImplementedError
