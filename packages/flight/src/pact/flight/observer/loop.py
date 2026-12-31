"""The program that runs the observer: search, follow, rewind, for as long as the mode allows."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from pact.common.contracts.commands import CommandReply
from pact.common.contracts.devices import Cameras, Clock, Storage
from pact.common.contracts.health import ObserverHealth
from pact.common.contracts.messages import (
    EncounterReport,
    FaultNotice,
    ImageSaved,
    MotionReport,
    ObserverCommand,
    PointingRequest,
    SettingsTried,
    TrySettings,
    UseSettings,
)
from pact.common.vision.model import Model
from pact.flight.tracking.geometry import View

type ObserverMessage = (
    PointingRequest
    | FaultNotice
    | ImageSaved
    | EncounterReport
    | ObserverHealth
    | CommandReply
    | SettingsTried
)
type ObserverInput = MotionReport | ObserverCommand | TrySettings | UseSettings


@dataclass(frozen=True, slots=True, kw_only=True)
class ObserverDevices:
    """All that the observer uses from outside.

    Attributes:
        cameras: Nobody else may use them.
        clock: Real or simulated.
        images: The imagery drive. The observer only adds files to it.
        uploads: Where the courier keeps what the ground has sent.
        load_model: Prepares a model file to run. Raises `ValueError` if the file cannot be used
            and `RuntimeError` if the library that runs it fails.
    """

    cameras: Cameras
    clock: Clock
    images: Storage
    uploads: Storage
    load_model: Callable[[bytes], Model]


class ObserverLoop:
    """Holds the cameras, the model and the encounter between steps."""

    def __init__(self, devices: ObserverDevices, view: View) -> None:
        """Load the last orbit data and attitude plan. The cameras stay off.

        The settings come from the courier, and name the calibration and the model to load. What
        cannot be loaded becomes a problem in the next `ObserverHealth`.

        Args:
            devices: Real or simulated.
            view: Of the aligned image.
        """
        raise NotImplementedError

    def step(self, received: Sequence[ObserverInput]) -> list[ObserverMessage]:
        """Take and examine at most one pair, then ask for the next angle.

        New settings pass a test only if the model that they name passes `may_fly` on the examples
        kept on board. They count from the `UseSettings` that follows. An `EncounterReport` waits
        until its encounter can no longer go on (TRK-006).

        Devices or a model that fail become a problem in `ObserverHealth`, not an error;
        a fault also becomes a `FaultNotice` for `motion` (SAF-010).

        Args:
            received: The messages since the last step, oldest first.

        Returns:
            Requests for `motion` and news for the courier, in the order they arose.
        """
        raise NotImplementedError
