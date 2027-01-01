"""Cameras that photograph the simulated scene, with all the flaws of real ones."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import override

from pact.bench.world.clock import SimulatedClock
from pact.bench.world.orbit import ExperimentState
from pact.bench.world.scene import Optics, Scene
from pact.common.contracts.configuration import Exposure
from pact.common.contracts.devices import Cameras
from pact.common.contracts.images import Band, MatchedPair
from pact.common.contracts.units import Celsius, Radians, Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class CameraTruth:
    """The simulated hardware.

    Attributes:
        visible: The color camera.
        swir: The short-wave infrared camera.
        swir_rotation: How far it is turned relative to the other one; positive is clockwise.
        surroundings: The temperature that the cameras have after a long rest.
        seed: Decides the noise and the broken pixels.
    """

    visible: Optics
    swir: Optics
    swir_rotation: Radians
    surroundings: Celsius
    seed: int


class SimulatedCameras(Cameras):
    """Draws what both sensors would record, and warms up while switched on."""

    def __init__(
        self,
        truth: CameraTruth,
        scene: Scene,
        experiment: Callable[[Seconds], ExperimentState],
        clock: SimulatedClock,
        true_angle: Callable[[], Radians],
    ) -> None:
        """Mount the cameras on a gimbal. They are off.

        Args:
            truth: The simulated hardware.
            scene: What there is to see.
            experiment: Tells for any true UTC where from, mount included. Asked for every exposure.
            clock: When.
            true_angle: Reads the real off-nadir angle of the gimbal.
        """
        raise NotImplementedError

    @override
    def switch_on(self) -> None:
        raise NotImplementedError

    @override
    def switch_off(self) -> None:
        raise NotImplementedError

    @override
    def take_pair(self, visible: Exposure, swir: Exposure) -> MatchedPair:
        raise NotImplementedError

    @override
    def temperature(self, band: Band) -> Celsius | None:
        raise NotImplementedError
