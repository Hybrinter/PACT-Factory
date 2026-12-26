"""What only the Jetson offers: its temperature, its watchdog and its GPU."""

from pact.common.contracts.units import Celsius
from pact.common.vision.model import Model


def computer_temperature() -> Celsius:
    """Read the sensors on the chip.

    Returns:
        The hottest of them.

    Raises:
        DeviceError: If no sensor can be read.
    """
    raise NotImplementedError


def feed_watchdog() -> None:
    """Prove that this process is alive. If it stops doing so, the system restarts the process.

    Raises:
        DeviceError: If the watchdog cannot be reached.
    """
    raise NotImplementedError


def load_model(data: bytes) -> Model:
    """Prepare a model to run on the GPU.

    Args:
        data: The whole model file.

    Returns:
        The model after a trial run, so that the first real image is not slower than the others.

    Raises:
        ValueError: If the file is damaged or needs something that this computer lacks.
        RuntimeError: If the GPU library fails.
    """
    raise NotImplementedError
