"""Cameras that photograph the simulated scene, with all the flaws of real ones."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import override

import numpy as np

from pact.bench.world.clock import SimulatedClock
from pact.bench.world.gimbal import SimulatedGimbal
from pact.bench.world.lens import spread, spread_of
from pact.bench.world.orbit import ExperimentState
from pact.bench.world.scene import ImagePlaces, Optics, Scene, TrueView
from pact.bench.world.sensors import Sensor, SimulatedSensor
from pact.bench.world.sightlines import pixels_of, places_at
from pact.common.contracts.configuration import Exposure
from pact.common.contracts.devices import Cameras, DeviceError
from pact.common.contracts.images import Band, Frame, MatchedPair
from pact.common.contracts.units import Celsius, Meters, Pixels, Radians, Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class CameraTruth:
    """The simulated hardware.

    Attributes:
        visible: The color camera.
        swir: The short-wave infrared camera.
        swir_rotation: How far it is turned relative to the other one; positive is clockwise.
        surroundings: The temperature that the cameras have after a long rest.
        warmed: The temperature that they reach if they stay on.
        warming_time: How long it takes until about two thirds of the way are done.
        seed: Decides the noise and the broken pixels.
    """

    visible: Sensor
    swir: Sensor
    swir_rotation: Radians
    surroundings: Celsius
    warmed: Celsius
    warming_time: Seconds
    seed: int


def _places(optics: Optics, rotation: Radians) -> tuple[ImagePlaces, ImagePlaces]:
    """Tell where the pixels of a camera lie in the image of one that is not turned."""
    middle_row, middle_column = (optics.height - 1) / 2, (optics.width - 1) / 2
    down = np.arange(optics.height, dtype=np.float64)[:, None] - middle_row
    aside = np.arange(optics.width, dtype=np.float64) - middle_column
    cosine, sine = math.cos(float(rotation)), math.sin(float(rotation))
    return (
        (middle_row + down * cosine + aside * sine).astype(np.float32),
        (middle_column + aside * cosine - down * sine).astype(np.float32),
    )


class SimulatedCameras(Cameras):
    """Draws what both sensors would record, and warms up while switched on."""

    def __init__(
        self,
        truth: CameraTruth,
        scene: Scene,
        experiment: Callable[[Seconds], ExperimentState],
        clock: SimulatedClock,
        gimbal: SimulatedGimbal,
    ) -> None:
        """Mount the cameras on a gimbal. They are off.

        Args:
            truth: The simulated hardware.
            scene: What there is to see.
            experiment: Tells for any true UTC where from, mount included. Asked for every exposure.
            clock: When.
            gimbal: What turns them.
        """
        self._truth = truth
        self._scene = scene
        self._experiment = experiment
        self._clock = clock
        self._gimbal = gimbal
        self._sensors = {
            one.band: SimulatedSensor(one, truth.seed) for one in (truth.visible, truth.swir)
        }
        self._chance = np.random.default_rng(truth.seed)
        self._is_on = False
        self._switched_at = clock.elapsed()
        self._switched_with = truth.surroundings

    def _warmth(self) -> Celsius:
        """Work out how warm the cameras are now."""
        truth = self._truth
        end = truth.warmed if self._is_on else truth.surroundings
        passed = self._clock.elapsed() - self._switched_at
        left = math.exp(-float(passed) / float(truth.warming_time))
        return Celsius(float(end) + left * (float(self._switched_with) - float(end)))

    def _switch(self, *, on: bool) -> None:
        """Begin to warm up or to cool down from the present temperature."""
        self._switched_with = self._warmth()
        self._switched_at = self._clock.elapsed()
        self._is_on = on

    @override
    def switch_on(self) -> None:
        self._switch(on=True)

    @override
    def switch_off(self) -> None:
        self._switch(on=False)

    def _view(self, optics: Optics, later: Seconds) -> TrueView:
        """Tell where a camera looks some moments from now, if the gimbal turns on as it does."""
        return TrueView(
            experiment=self._experiment(self._clock.true_utc() + later),
            gimbal_angle=self._gimbal.true_angle() + self._gimbal.true_rate() * later,
            optics=optics,
        )

    def _smear(self, optics: Optics, duration: Seconds) -> tuple[Pixels, Pixels]:
        """Find how far the middle of the image moves over the ground during an exposure."""
        middle = np.array([(optics.height - 1) / 2]), np.array([(optics.width - 1) / 2])
        seen = places_at(self._view(optics, Seconds(0.0)), *middle, Meters(0))
        before, after = (
            pixels_of(self._view(optics, side * duration), seen)[0][0] for side in (-0.5, 0.5)
        )
        down, aside = (after - before).tolist()
        return Pixels(down), Pixels(aside)

    def _taken(self, sensor: Sensor, rotation: Radians, exposure: Exposure) -> Frame:
        """Take one frame, with the middle of its exposure now."""
        optics = sensor.optics
        view = self._view(optics, Seconds(0.0))
        light = self._scene.light(view, sensor.band, *_places(optics, rotation))
        smear = self._smear(optics, exposure.exposure_duration)
        camera, warmth = self._sensors[sensor.band], self._warmth()
        electrons = camera.electrons(spread(light, spread_of(sensor.blur, smear)))
        return Frame(
            band=sensor.band,
            pixels=camera.record(electrons, exposure, warmth, self._chance),
            taken_at=self._clock.utc(),
            taken_at_uptime=self._clock.uptime(),
            exposure=exposure.exposure_duration,
            gain=exposure.gain_factor,
            sensor_temperature=warmth,
        )

    @override
    def take_pair(self, visible: Exposure, swir: Exposure) -> MatchedPair:
        if not self._is_on:
            raise DeviceError("the cameras are off")
        truth = self._truth
        return MatchedPair(
            visible=self._taken(truth.visible, Radians(0.0), visible),
            swir=self._taken(truth.swir, truth.swir_rotation, swir),
        )

    @override
    def temperature(self, band: Band) -> Celsius | None:
        return self._warmth() if self._is_on else None
