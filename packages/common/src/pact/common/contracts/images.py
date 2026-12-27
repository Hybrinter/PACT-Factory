"""Camera frames, the images made from them, and what was found in an image.

Pixel (0, 0) is the upper left one. Rows count downwards and columns to the right.
"""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray

from pact.common.contracts.units import Celsius, Pixels, Radians, Seconds, Unitless

type RawPixels = NDArray[np.uint16]
type ImagePixels = NDArray[np.float32]
type PixelMask = NDArray[np.bool_]
type PlumeMask = PixelMask


class Band(StrEnum):
    """Which of the two cameras saw something."""

    VISIBLE = "visible"
    SWIR = "swir"


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Frame:
    """What one camera delivers, before any correction.

    Attributes:
        band: The camera that took it.
        pixels: Sensor counts by row and column. The visible camera has a color filter over each
            pixel, so its colors are still interleaved.
        taken_at: The middle of the exposure.
        taken_at_uptime: The same moment, for finding out where the gimbal pointed.
        exposure: How long the sensor collected light.
        gain: Amplification as a factor, where 1 leaves the signal as it is.
        sensor_temperature: The sensor's own reading during the exposure.
    """

    band: Band
    pixels: RawPixels
    taken_at: Seconds
    taken_at_uptime: Seconds
    exposure: Seconds
    gain: Unitless
    sensor_temperature: Celsius


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MatchedPair:
    """Two frames of the same scene, exposed at the same moment.

    Attributes:
        visible: From the color camera.
        swir: From the short-wave infrared camera, which has another resolution.
    """

    visible: Frame
    swir: Frame


@dataclass(frozen=True, slots=True, kw_only=True)
class Quality:
    """How useful an image is, whatever it shows.

    Attributes:
        sharpness: From 0 for fully blurred to 1 for as sharp as the optics allow.
        cloud_cover: The share of the area hidden by clouds, from 0 to 1.
        badly_exposed: The share of pixels too dark or too bright to use, from 0 to 1.
        score: All of these in one number, from 0 for useless to 1 for best. Ranks images for
            downlink and deletion.
    """

    sharpness: Unitless
    cloud_cover: Unitless
    badly_exposed: Unitless
    score: Unitless


@dataclass(frozen=True, slots=True, kw_only=True)
class PlumeRegion:
    """Connected pixels that the model believes show a plume, or a part of one.

    Attributes:
        row: The center of the region, downwards from the upper edge of the aligned image.
        column: The center of the region, to the right from the left edge of the aligned image.
        pixel_count: The size of the region.
        confidence: The mean score of its pixels, from 0 to 1.
        is_cut: Whether it touches the upper or lower edge of the image, so that its true center may
            lie elsewhere.
    """

    row: Pixels
    column: Pixels
    pixel_count: int
    confidence: Unitless
    is_cut: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class ImageRecord:
    """What is known about a matched pair without opening it.

    Attributes:
        image_id: Names the pair, on board and on the ground. Never used twice in the mission.
        encounter_id: The encounter it belongs to, or nothing if it was taken in search or
            rewind mode. The image that starts an encounter belongs to it.
        taken_at: The middle of the exposure.
        off_nadir_angle: Where the gimbal pointed, or nothing if that was not known.
        quality: The judgment made on board.
        plumes: The regions found on board, largest first; empty if there were none.
        model_name: The model that looked for them.
    """

    image_id: str
    encounter_id: str | None
    taken_at: Seconds
    off_nadir_angle: Radians | None
    quality: Quality
    plumes: tuple[PlumeRegion, ...]
    model_name: str
