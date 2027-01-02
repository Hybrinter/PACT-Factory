"""Sensors that turn light into counts, with the flaws of real ones (SIM-003, SIM-004)."""

from dataclasses import dataclass
from functools import cache
from importlib import resources

import numpy as np
from numpy.typing import NDArray

from pact.bench.world.scene import Light, Optics
from pact.common.contracts.configuration import Exposure
from pact.common.contracts.images import Band, RawPixels
from pact.common.contracts.units import Celsius, Meters, Pixels, Unitless

COLORS = ("red", "green", "blue")
PATTERN = ((2, 1), (1, 0))
DOUBLES_EVERY = 8.0
DARK_SPREAD = 0.3

type Values = NDArray[np.float64]
type Image = NDArray[np.float32]


@dataclass(frozen=True, slots=True, kw_only=True)
class Readout:
    """One way in which a sensor can be read.

    Attributes:
        gain: The smallest gain factor for which it is used.
        well: How many electrons a pixel can hold.
        noise: What reading adds to every pixel: one standard deviation, in electrons.
    """

    gain: Unitless
    well: Unitless
    noise: Unitless


@dataclass(frozen=True, slots=True, kw_only=True)
class Sensor:
    """A simulated camera with its lens.

    Attributes:
        band: Which of the two it is.
        optics: Its size and focal length.
        pitch: From one pixel to the next.
        f_number: The focal length divided by the opening of the lens.
        transmission: The share of light that the lens lets through.
        blur: One standard deviation of the spot that the lens makes of a point.
        readouts: At least one, by rising gain.
        dark_rate: How many electrons warmth frees per second in a typical pixel at 20 degC.
        unevenness: One standard deviation of how much better or worse pixels respond.
        broken: The share of pixels that always give the same count, whatever they see.
        offset: The count without any light.
        highest: The largest count. A full pixel at gain 1 gives this.
    """

    band: Band
    optics: Optics
    pitch: Meters
    f_number: Unitless
    transmission: Unitless
    blur: Pixels
    readouts: tuple[Readout, ...]
    dark_rate: Unitless
    unevenness: Unitless
    broken: Unitless
    offset: int
    highest: int


def color_camera() -> Sensor:
    """Describe our color camera as far as `hardware/payload.toml` knows it.

    Returns:
        A sensor whose uneven and broken pixels, dark electrons and counts are assumptions.
    """
    return Sensor(
        band=Band.VISIBLE,
        optics=Optics(height=2160, width=4096, focal_length=Pixels(100e-3 / 3.45e-6)),
        pitch=Meters(3.45e-6),
        f_number=2.8,
        transmission=0.8,
        blur=Pixels(1.7 / 3.45),
        readouts=(Readout(gain=1, well=10_000, noise=2.5),),
        dark_rate=2,
        unevenness=0.006,
        broken=1e-5,
        offset=60,
        highest=4095,
    )


def infrared_camera() -> Sensor:
    """Describe our short-wave infrared camera in the same way, without a filter.

    Returns:
        A sensor with the same assumptions, and both of its gains.
    """
    return Sensor(
        band=Band.SWIR,
        optics=Optics(height=1024, width=1280, focal_length=Pixels(50e-3 / 5e-6)),
        pitch=Meters(5e-6),
        f_number=4,
        transmission=0.8,
        blur=Pixels(3 / 5),
        readouts=(
            Readout(gain=1, well=180_000, noise=80),
            Readout(gain=4.5, well=40_000, noise=50),
        ),
        dark_rate=8000,
        unevenness=0.01,
        broken=0.005,
        offset=60,
        highest=4095,
    )


@cache
def responses(band: Band) -> Values:
    """Look up how sensors answer to light. `pact-scenery cameras` has made the table.

    Args:
        band: Of the camera.

    Returns:
        How many electrons light frees, per joule and micrometer. One row for each color of pixels
        (red, green, blue, or a single one for infrared) and one column for each narrow band.
    """
    text = (resources.files("pact.bench.world") / "records" / "responses.csv").read_text("utf-8")
    rows = [line.split(",") for line in text.splitlines()[1:]]
    wanted = COLORS if band is Band.VISIBLE else ("infrared",)
    known = {row[0]: [float(one) for one in row[1:] if one] for row in rows}
    return np.array([known[name] for name in wanted])


class SimulatedSensor:
    """One sensor whose pixels all differ a little, and always in the same way."""

    def __init__(self, truth: Sensor, seed: int) -> None:
        """Draw the flaws of every pixel, which then stay.

        Args:
            truth: What kind it is.
            seed: Decides which pixels are better, worse or broken.
        """
        self._truth = truth
        shape = truth.optics.height, truth.optics.width
        chance = np.random.default_rng([seed, 1 + list(Band).index(truth.band)])
        normal = chance.standard_normal(shape, dtype=np.float32)
        self._sensitivity = np.maximum(1 + np.float32(truth.unevenness) * normal, 0)
        normal = chance.standard_normal(shape, dtype=np.float32)
        self._dark = np.float32(truth.dark_rate) * np.exp(np.float32(DARK_SPREAD) * normal)
        self._broken = np.flatnonzero(chance.random(shape, dtype=np.float32) < truth.broken)
        self._stuck = chance.integers(0, truth.highest + 1, len(self._broken))

    def electrons(self, light: Light) -> Image:
        """Find how fast light fills the pixels.

        Args:
            light: As `Scene.light` gives it, after the lens has spread it.

        Returns:
            Electrons per second by row and column, before the flaws of single pixels.
        """
        truth = self._truth
        opening = np.pi * truth.transmission / (4 * truth.f_number**2) * float(truth.pitch) ** 2
        each = light @ (opening * responses(truth.band).T).astype(np.float32)
        found: Image = each[..., 0].copy()
        if truth.band is Band.VISIBLE:
            for row, colors in enumerate(PATTERN):
                for column, color in enumerate(colors):
                    found[row::2, column::2] = each[row::2, column::2, color]
        return found

    def record(
        self,
        electrons: Image,
        exposure: Exposure,
        temperature: Celsius,
        chance: np.random.Generator,
    ) -> RawPixels:
        """Expose and read the sensor once.

        Args:
            electrons: How fast light fills each pixel, per second.
            exposure: How long, and with which gain.
            temperature: Of the sensor.
            chance: Draws the noise.

        Returns:
            Counts by row and column.

        Raises:
            ValueError: If the gain is smaller than the sensor can have.
        """
        truth, gain = self._truth, exposure.gain_factor
        fitting = [one for one in truth.readouts if one.gain <= gain]
        if not fitting:
            raise ValueError(f"this sensor cannot have a gain of {gain}")
        readout, duration = fitting[-1], np.float32(exposure.exposure_duration)
        warmth = np.float32(2 ** ((float(temperature) - 20) / DOUBLES_EVERY))
        mean = duration * (electrons * self._sensitivity + warmth * self._dark)
        noise = chance.standard_normal(mean.shape, dtype=np.float32) * np.sqrt(mean)
        held = np.clip(mean + noise, 0, np.float32(readout.well))
        held += np.float32(readout.noise) * chance.standard_normal(mean.shape, dtype=np.float32)
        per_electron = gain * (truth.highest - truth.offset) / truth.readouts[0].well
        counts = np.rint(held * np.float32(per_electron)) + truth.offset
        pixels: RawPixels = np.clip(counts, 0, truth.highest).astype(np.uint16)
        pixels.ravel()[self._broken] = self._stuck
        return pixels
