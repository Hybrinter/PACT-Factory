"""The JAI visible and Attollo SWIR cameras, both triggered by one signal (HAR-022)."""

from typing import override

from pact.common.contracts.configuration import Exposure
from pact.common.contracts.devices import Cameras
from pact.common.contracts.images import Band, MatchedPair
from pact.common.contracts.units import Celsius


class RealCameras(Cameras):
    """Both cameras on their real connections."""

    def __init__(self, visible_address: str, swir_address: str) -> None:
        """Remember where the cameras are. Nothing is switched on yet.

        Args:
            visible_address: Where the operating system lists the color camera.
            swir_address: Where it lists the short-wave infrared camera.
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
