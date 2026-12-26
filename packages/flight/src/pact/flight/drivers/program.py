"""Starting the flight processes on the real computer, each as a program of its own.

If one stops, the operating system starts it again. `motion` then begins in safe mode (SAF-001).
"""

from pact.common.contracts.devices import Link


def run_motion() -> None:
    """Connect `MotionLoop` to the real gimbal and repeat its step at a steady pace.

    Raises:
        DeviceError: If the gimbal's controller or the watchdog cannot be reached.
    """
    raise NotImplementedError


def run_observer() -> None:
    """Connect `ObserverLoop` to the real cameras and GPU and repeat its step.

    Raises:
        DeviceError: If the watchdog or a drive cannot be reached.
    """
    raise NotImplementedError


def run_courier(link: Link) -> None:
    """Connect `CourierLoop` to the real drives and repeat its step.

    Args:
        link: To the carrier. Its driver is confidential, so the private repository passes it in.

    Raises:
        DeviceError: If the watchdog or a drive cannot be reached.
    """
    raise NotImplementedError
