"""What the bench can test: today a stand-in on an ordinary computer, later a real Jetson."""

import hashlib
import platform
from dataclasses import dataclass
from typing import Protocol, override

from pact.common.contracts.configuration import read_flight_settings
from pact.common.settings_file import read_card
from pact.common.software import installed_software
from pact.ground.evidence import Level


@dataclass(frozen=True, slots=True, kw_only=True)
class Loaded:
    """The digests of what a payload really uses, worked out from its own files.

    Attributes:
        card: Of the settings card, or empty if there is none.
        model: Of the model, or empty if none is loaded.
        calibration: Of the calibration, or empty if none is loaded.
    """

    card: str
    model: str
    calibration: str


class PayloadUnderTest(Protocol):
    """A payload that the bench can reach."""

    @property
    def level(self) -> Level:
        """Which parts of it are real."""
        ...

    def software(self) -> str:
        """Ask which software is installed (DAT-016).

        Returns:
            The digest that the payload worked out itself.
        """
        ...

    def system(self) -> str:
        """Ask for the operating system and the GPU libraries.

        Returns:
            Their names and versions.
        """
        ...

    def use_card(self, card: bytes) -> None:
        """Send a settings card and have it used.

        Args:
            card: The exact bytes.

        Raises:
            ValueError: If the payload refuses it. It then keeps the card that it had.
        """
        ...

    def loaded(self) -> Loaded:
        """Ask what is in use now.

        Returns:
            Digests that the payload worked out itself.
        """
        ...


class SoftwareOnlyPayload(PayloadUnderTest):
    """A stand-in that has the flight software's own code for reading cards, but no hardware.

    It has neither a model nor a calibration, and says so. It also takes test cards, so that the
    way to a flight card can be rehearsed.
    """

    def __init__(self) -> None:
        """Start without a card."""
        self._card = ""

    @property
    @override
    def level(self) -> Level:
        return Level.SIL

    @override
    def software(self) -> str:
        return installed_software()

    @override
    def system(self) -> str:
        return f"stand-in on {platform.system()} {platform.machine()}"

    @override
    def use_card(self, card: bytes) -> None:
        read_card(card, read_flight_settings, allow_test=True)
        self._card = hashlib.sha256(card).hexdigest()

    @override
    def loaded(self) -> Loaded:
        return Loaded(card=self._card, model="", calibration="")
