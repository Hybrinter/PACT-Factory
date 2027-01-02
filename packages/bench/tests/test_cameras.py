"""Tests of the simulated cameras, over an Earth whose light is a formula of the place."""

import math
from collections.abc import Callable
from dataclasses import replace
from typing import override

import numpy as np
import pytest
import satkit
from hypothesis import given, settings
from hypothesis import strategies as st

from pact.bench.world.cameras import CameraTruth, SimulatedCameras
from pact.bench.world.clock import SimulatedClock
from pact.bench.world.gimbal import Mechanics, SimulatedGimbal
from pact.bench.world.orbit import ExperimentState
from pact.bench.world.scene import ImagePlaces, Light, Optics, PlumeTruth, Scene, TrueView
from pact.bench.world.sensors import Readout, Sensor
from pact.common.contracts.configuration import Exposure
from pact.common.contracts.devices import DeviceError
from pact.common.contracts.images import Band
from pact.common.contracts.orbit import Attitude, Position, StationState, Velocity
from pact.common.contracts.units import (
    Celsius,
    Meters,
    MetersPerSecond,
    Pixels,
    Radians,
    RadiansPerSecond,
    Seconds,
)

START = 1_781_950_000.0
LEVEL = Attitude(w=1, x=0, y=0, z=0)
COLOR = Sensor(
    band=Band.VISIBLE,
    optics=Optics(height=90, width=120, focal_length=Pixels(29_000)),
    pitch=Meters(3.45e-6),
    f_number=2.8,
    transmission=0.8,
    blur=Pixels(0.5),
    readouts=(Readout(gain=1, well=1e7, noise=0),),
    dark_rate=0,
    unevenness=0,
    broken=0,
    offset=0,
    highest=60_000,
)
TRUTH = CameraTruth(
    visible=COLOR,
    swir=replace(
        COLOR,
        band=Band.SWIR,
        pitch=Meters(5e-6),
        optics=Optics(height=60, width=80, focal_length=Pixels(10_000)),
    ),
    swir_rotation=Radians(0),
    surroundings=Celsius(5),
    warmed=Celsius(35),
    warming_time=Seconds(600),
    seed=3,
)
MECHANICS = Mechanics(
    front_stop=Radians(0),
    back_stop=Radians(2.5),
    reference=Radians(math.pi / 2),
    highest_rate=RadiansPerSecond(0.1),
    encoder_step=Radians(1e-5),
    longest_run=Seconds(1000),
    shortest_pause=Seconds(1),
)


def flying(moment: Seconds) -> ExperimentState:
    """Fly east over the equator, with 7.66 km/s over the turning Earth."""
    along = 7660 * (float(moment) - START) / 6_793_137
    x, y, z = satkit.itrfcoord(
        latitude_deg=0, longitude_deg=math.degrees(along), altitude=415_000
    ).vector.tolist()
    station = StationState(
        valid_at=moment,
        position=Position(x=Meters(x), y=Meters(y), z=Meters(z)),
        velocity=Velocity(
            x=MetersPerSecond(-7660 * math.sin(along)),
            y=MetersPerSecond(7660 * math.cos(along)),
            z=MetersPerSecond(0),
        ),
        attitude=LEVEL,
    )
    return ExperimentState(station=station, attitude=LEVEL)


class Wall(Scene):
    """Gives light by pixel, and remembers from where it was looked at."""

    def __init__(self, pattern: Callable[[ImagePlaces, ImagePlaces], ImagePlaces]) -> None:
        self.pattern = pattern
        self.views: list[TrueView] = []

    @override
    def light(self, view: TrueView, band: Band, rows: ImagePlaces, columns: ImagePlaces) -> Light:
        self.views.append(view)
        bands = 3 if band is Band.VISIBLE else 6
        return np.repeat(self.pattern(rows, columns)[..., None], bands, axis=-1)

    @override
    def truth(
        self, view: TrueView, band: Band, rows: ImagePlaces, columns: ImagePlaces
    ) -> tuple[PlumeTruth, ...]:
        return ()

    @override
    def without(self, plume: str) -> Scene:
        raise KeyError(plume)


class Bench:
    """Cameras over a wall, looking straight down."""

    def __init__(
        self,
        pattern: Callable[[ImagePlaces, ImagePlaces], ImagePlaces],
        truth: CameraTruth = TRUTH,
    ) -> None:
        self.clock = SimulatedClock(Seconds(START), Seconds(0.25))
        self.gimbal = SimulatedGimbal(MECHANICS, self.clock, Radians(math.pi / 2))
        self.gimbal.find_reference(RadiansPerSecond(0.1))
        assert self.gimbal.angle() is not None
        self.wall = Wall(pattern)
        self.cameras = SimulatedCameras(truth, self.wall, flying, self.clock, self.gimbal)


def exposure(seconds: float) -> Exposure:
    return Exposure(exposure_duration=Seconds(seconds), gain_factor=1)


def bright(rows: ImagePlaces, _: ImagePlaces) -> ImagePlaces:
    return np.full_like(rows, 100)


def line(rows: ImagePlaces, _: ImagePlaces) -> ImagePlaces:
    """Draw a bright line from left to right, 2 pixels wide."""
    return 1000 * np.exp(-((rows - 40) ** 2) / 8).astype(np.float32)


@settings(deadline=None)
@given(st.floats(0, 5000), st.floats(1e-4, 5e-3), st.floats(1e-4, 5e-3))
def test_frames_say_when_and_how_they_were_taken(
    waited: float, visible: float, swir: float
) -> None:
    """The computer's own clock is a quarter of a second ahead. The scene knows the true time."""
    bench = Bench(bright)
    bench.cameras.switch_on()
    bench.clock.advance(Seconds(waited))
    pair = bench.cameras.take_pair(exposure(visible), exposure(swir))
    for frame, sensor, taking in (
        (pair.visible, TRUTH.visible, visible),
        (pair.swir, TRUTH.swir, swir),
    ):
        assert frame.band is sensor.band
        assert frame.pixels.shape == (sensor.optics.height, sensor.optics.width)
        assert frame.pixels.dtype == np.uint16
        assert float(frame.taken_at) == pytest.approx(START + waited + 0.25)
        assert float(frame.taken_at_uptime) == pytest.approx(waited, abs=1e-8)
        assert float(frame.exposure) == taking
        assert frame.gain == 1
        assert frame.sensor_temperature == bench.cameras.temperature(sensor.band)
    assert {float(one.experiment.station.valid_at) for one in bench.wall.views} == {
        float(Seconds(START) + Seconds(round(waited, 9)))
    }


@settings(deadline=None)
@given(st.floats(1e-4, 2e-3), st.sampled_from([Band.VISIBLE, Band.SWIR]))
def test_longer_exposures_gather_more_light(seconds: float, band: Band) -> None:
    """Twice the time gives twice the counts."""
    bench = Bench(bright)
    bench.cameras.switch_on()
    first, second = (
        bench.cameras.take_pair(exposure(one), exposure(one)) for one in (seconds, 2 * seconds)
    )
    short, long = (one.visible if band is Band.VISIBLE else one.swir for one in (first, second))
    assert long.pixels.mean() / short.pixels.mean() == pytest.approx(2, rel=0.03)


@settings(max_examples=25, deadline=None)
@given(st.floats(-0.03, 0.03), st.floats(5e-4, 3e-3))
def test_movement_smears_along_the_track(rate: float, seconds: float) -> None:
    """The ground passes by. A gimbal that turns back follows it, and one that turns ahead adds."""
    bench = Bench(line)
    bench.cameras.switch_on()
    if abs(rate) > 1e-4:
        bench.gimbal.move(
            Radians(math.pi / 2 + math.copysign(0.5, rate)), RadiansPerSecond(abs(rate))
        )
    taken = bench.cameras.take_pair(exposure(seconds), exposure(seconds))
    ground = 7660 * 6_378_137 / 6_793_137 / 415_000
    moved = 29_000 * (ground - (rate if abs(rate) > 1e-4 else 0)) * seconds
    column = taken.visible.pixels[1::2, 1::2].astype(float).mean(axis=1)
    rows = np.arange(1, 90, 2)
    middle = np.average(rows, weights=column)
    variance = np.average((rows - middle) ** 2, weights=column)
    assert middle == pytest.approx(40, abs=0.1)
    assert variance == pytest.approx(4 + 0.25 + 1 / 12 + moved**2 / 12, rel=0.05)


@settings(deadline=None)
@given(st.floats(-0.2, 0.2))
def test_a_turned_camera_sees_a_turned_scene(rotation: float) -> None:
    """Turned clockwise, it sees what is right of the middle higher up in its image."""
    bench = Bench(
        lambda rows, columns: 10 + rows + 0 * columns,
        replace(TRUTH, swir_rotation=Radians(rotation)),
    )
    bench.cameras.switch_on()
    pixels = bench.cameras.take_pair(exposure(1e-3), exposure(2e-2)).swir.pixels.astype(float)
    down = (pixels[40:50] - pixels[10:20]).mean() / 30
    aside = (pixels[:, 50:70] - pixels[:, 10:30]).mean() / 40
    assert aside / down == pytest.approx(math.tan(rotation), abs=0.03)


@settings(deadline=None)
@given(st.floats(0, 3000), st.floats(0, 3000))
def test_cameras_warm_up_and_cool_down(running: float, resting: float) -> None:
    """Two thirds of the way in 10 minutes. Nobody can ask while they are off."""
    bench = Bench(bright)
    assert bench.cameras.temperature(Band.VISIBLE) is None
    bench.cameras.switch_on()
    bench.clock.advance(Seconds(running))
    warm = 35 - 30 * math.exp(-running / 600)
    found = bench.cameras.temperature(Band.SWIR)
    assert found is not None
    assert float(found) == pytest.approx(warm, abs=1e-3)
    bench.cameras.switch_off()
    bench.clock.advance(Seconds(resting))
    assert bench.cameras.temperature(Band.SWIR) is None
    with pytest.raises(DeviceError, match="off"):
        bench.cameras.take_pair(exposure(1e-3), exposure(1e-3))
    bench.cameras.switch_on()
    again = bench.cameras.temperature(Band.VISIBLE)
    assert again is not None
    assert float(again) == pytest.approx(5 + (warm - 5) * math.exp(-resting / 600), abs=1e-3)
