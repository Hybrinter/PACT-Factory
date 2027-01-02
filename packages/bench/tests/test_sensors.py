"""Tests of simulated sensors: electrons by hand, and the statistics of their flaws."""

import math
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.world.scene import Optics
from pact.bench.world.sensors import (
    Readout,
    Sensor,
    SimulatedSensor,
    color_camera,
    infrared_camera,
    responses,
)
from pact.common.contracts.configuration import Exposure
from pact.common.contracts.images import Band, RawPixels
from pact.common.contracts.units import Celsius, Meters, Pixels, Seconds

COLOR = Sensor(
    band=Band.VISIBLE,
    optics=Optics(height=120, width=160, focal_length=Pixels(1000)),
    pitch=Meters(3.45e-6),
    f_number=2.8,
    transmission=0.8,
    blur=Pixels(0.5),
    readouts=(Readout(gain=1, well=10_000, noise=2.5),),
    dark_rate=0,
    unevenness=0,
    broken=0,
    offset=100,
    highest=4095,
)
INFRARED = replace(
    COLOR,
    band=Band.SWIR,
    pitch=Meters(5e-6),
    f_number=4,
    readouts=(Readout(gain=1, well=180_000, noise=80), Readout(gain=4.5, well=40_000, noise=50)),
)
ROOM = Celsius(20)
SEEDS = st.integers(0, 10_000)


def exposure(seconds: float = 0.001, gain: float = 1) -> Exposure:
    return Exposure(exposure_duration=Seconds(seconds), gain_factor=gain)


def filled(sensor: Sensor, level: float) -> NDArray[np.float32]:
    """Let light free as many electrons in every pixel during a millisecond."""
    optics = sensor.optics
    return np.full((optics.height, optics.width), level * 1000, dtype=np.float32)


def taken(
    sensor: Sensor, level: float, taking: Exposure, warmth: Celsius = ROOM, seed: int = 1
) -> RawPixels:
    """Photograph a wall without any pattern."""
    chance = np.random.default_rng(seed)
    return SimulatedSensor(sensor, seed).record(filled(sensor, level), taking, warmth, chance)


@settings(deadline=None)
@given(st.lists(st.floats(1, 300), min_size=6, max_size=6), st.floats(1, 8))
def test_light_frees_electrons(levels: list[float], f_number: float) -> None:
    """Worked out from the cone of light that the lens lets through. Blue is the first pixel."""
    for sensor, size in ((COLOR, 3.45e-6), (INFRARED, 5e-6)):
        bands = 3 if sensor.band is Band.VISIBLE else 6
        light = np.tile(np.array(levels[:bands], dtype=np.float32), (12, 16, 1))
        small = replace(sensor.optics, height=12, width=16)
        found = SimulatedSensor(replace(sensor, f_number=f_number, optics=small), 1).electrons(
            light
        )
        falling = math.pi * 0.8 * size**2 / (4 * f_number**2)
        answers = [falling * float(row @ levels[:bands]) for row in responses(sensor.band)]
        assert found.shape == (12, 16)
        if sensor.band is Band.SWIR:
            assert found == pytest.approx(np.full_like(found, answers[0]), rel=1e-4)
            continue
        red, green, blue = answers
        corner = np.array([[blue, green], [green, red]])
        assert found == pytest.approx(np.tile(corner, (6, 8)), rel=1e-4)


def test_each_color_sees_its_own_light_best() -> None:
    """As in the curves of the sensor: green pixels answer most, and every color a bit to others."""
    colors = responses(Band.VISIBLE)
    assert colors.argmax(axis=1).tolist() == [2, 1, 0]
    assert colors.sum(axis=1).argmax() == 1
    assert colors.min() > 0
    assert responses(Band.SWIR).shape == (1, 6)


@settings(max_examples=20, deadline=None)
@given(st.floats(50, 7000), SEEDS, st.sampled_from([(1, 2.5), (2, 2.5)]))
def test_noise_comes_from_light_and_readout(
    level: float, seed: int, reading: tuple[float, float]
) -> None:
    """Their variances add up. A gain multiplies the signal and both noises."""
    gain, noise = reading
    level /= gain
    counts = taken(COLOR, level, exposure(gain=gain), seed=seed).astype(float) - 100
    per_electron = gain * 3995 / 10_000
    doubt = math.sqrt(level + noise**2) / math.sqrt(counts.size)
    assert counts.mean() / per_electron == pytest.approx(level, abs=5 * doubt + 0.02)
    spread = math.sqrt(level + noise**2 + 1 / 12 / per_electron**2)
    assert counts.std() / per_electron == pytest.approx(spread, rel=0.03)


@settings(deadline=None)
@given(st.floats(1.2, 50), st.sampled_from([(COLOR, 1), (INFRARED, 1), (INFRARED, 4.5)]))
def test_full_pixels_hold_no_more(times: float, reading: tuple[Sensor, float]) -> None:
    """At the lowest gain, a full pixel gives the highest count, except for the last noise."""
    sensor, gain = reading
    readout = sensor.readouts[-1 if gain > 1 else 0]
    counts = taken(sensor, times * readout.well, exposure(gain=gain))
    noise = gain * readout.noise / sensor.readouts[0].well * 3995
    assert counts.max() <= 4095
    assert np.median(counts) == pytest.approx(4095, abs=noise + 1)


@settings(deadline=None)
@given(st.floats(0.1, 30_000), SEEDS)
def test_high_gain_reads_with_less_noise(level: float, seed: int) -> None:
    """From a gain of 4.5 on, the infrared camera adds 50 electrons instead of 80."""
    low, high = (
        taken(INFRARED, level, exposure(gain=gain), seed=seed).std() / gain for gain in (4.4, 4.5)
    )
    assert high < low
    with pytest.raises(ValueError, match=r"cannot have a gain of 0\.5"):
        taken(INFRARED, level, exposure(gain=0.5))


@settings(deadline=None)
@given(st.floats(-20, 60), SEEDS)
def test_warmth_frees_electrons(temperature: float, seed: int) -> None:
    """Twice as many every 8 degrees, and not equally many in every pixel."""
    warm = replace(INFRARED, dark_rate=8000)
    counts = taken(warm, 0, exposure(0.1, 4.5), Celsius(temperature), seed).astype(float) - 100
    expected = 800 * 2 ** ((temperature - 20) / 8) * math.exp(0.3**2 / 2)
    found = counts.mean() * 180_000 / 3995 / 4.5
    assert found == pytest.approx(min(expected, 40_000), rel=0.05, abs=20)


@settings(max_examples=10, deadline=None)
@given(SEEDS, st.floats(0.005, 0.05), st.floats(0.005, 0.05))
def test_flaws_belong_to_the_pixels(seed: int, unevenness: float, broken: float) -> None:
    """In every image the same ones respond better or give nonsense. Each camera has its own."""
    flawed = SimulatedSensor(replace(COLOR, unevenness=unevenness, broken=broken), seed)
    chance = np.random.default_rng(seed)
    images = [
        flawed.record(filled(COLOR, 4000), exposure(), ROOM, chance).astype(float)
        for _ in range(12)
    ]
    steady = np.std(images, axis=0) == 0
    assert steady.mean() == pytest.approx(broken, abs=0.005)
    mean = np.mean(images, axis=0)[~steady] - 100
    drawn = math.sqrt(unevenness**2 + (4000 + 2.5**2) / 12 / 4000**2)
    assert mean.std() / mean.mean() == pytest.approx(drawn, rel=0.05)
    other = SimulatedSensor(replace(COLOR, unevenness=unevenness), seed + 1)
    image = other.record(filled(COLOR, 4000), exposure(), ROOM, chance)[~steady]
    assert abs(np.corrcoef(image, mean)[0, 1]) < 0.05


@settings(deadline=None)
@given(SEEDS)
def test_noise_has_nothing_to_do_with_the_flaws(seed: int) -> None:
    """Even if both are drawn with the same seed. Otherwise a mean of images would show it."""
    uneven = SimulatedSensor(replace(COLOR, unevenness=0.02), seed)
    even = SimulatedSensor(COLOR, seed)
    first = uneven.record(filled(COLOR, 9000), exposure(0.0005), ROOM, np.random.default_rng(1))
    second = even.record(filled(COLOR, 9000), exposure(0.0005), ROOM, np.random.default_rng(1))
    noise = even.record(filled(COLOR, 9000), exposure(0.0005), ROOM, np.random.default_rng(seed))
    flaws = first.astype(float) - second
    assert abs(np.corrcoef(flaws.ravel(), noise.ravel())[0, 1]) < 0.05


@settings(deadline=None)
@given(st.sampled_from(["visible", "swir"]), st.integers(0, 9))
def test_our_cameras_are_those_of_the_record(name: str, fact: int) -> None:
    """Every number that `hardware/payload.toml` knows is the same here."""
    path = Path(__file__).parents[3] / "hardware" / "payload.toml"
    known = tomllib.loads(path.read_text(encoding="utf-8"))
    camera, lens = known[f"{name}_camera"], known[f"{name}_lens"]
    found = color_camera() if name == "visible" else infrared_camera()
    wells = ["well"] if name == "visible" else ["low_gain_well", "high_gain_well"]
    noises = ["read_noise"] if name == "visible" else ["low_gain_noise", "high_gain_noise"]
    pitch = camera["pitch"]["value"]
    pairs = [
        (found.optics.height, camera["rows"]["value"]),
        (found.optics.width, camera["columns"]["value"]),
        (float(found.pitch) * 1e6, pitch),
        (float(found.optics.focal_length) * pitch / 1000, lens["focal_length"]["value"]),
        (found.f_number, lens["f_number"]["value"]),
        (found.transmission, lens["transmission"]["value"]),
        (float(found.blur) * pitch, lens["blur"]["value"]),
        ([one.well for one in found.readouts], [camera[one]["value"] for one in wells]),
        ([one.noise for one in found.readouts], [camera[one]["value"] for one in noises]),
        (found.band.value, name),
    ]
    here, there = pairs[fact]
    assert here == pytest.approx(there) if fact < 9 else here == there
