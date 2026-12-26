"""Where the station truly is. Checked against published data, never against flight (SIM-001)."""

from dataclasses import dataclass

from pact.common.contracts.orbit import Attitude, OrbitData, StationState
from pact.common.contracts.units import Meters, Radians, Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class TrueOrbit:
    """A nearly circular orbit, and how the station flies in it.

    Attributes:
        epoch_at: When the station crosses the equator northwards at `node_longitude`.
        altitude: Above the equator's radius.
        inclination: Between the orbit and the equator.
        node_longitude: Of that crossing; positive is east.
        attitude: The station's constant true attitude.
    """

    epoch_at: Seconds
    altitude: Meters
    inclination: Radians
    node_longitude: Radians
    attitude: Attitude


def true_state(orbit: TrueOrbit, moment: Seconds) -> StationState:
    """Compute where the station really is, by a method other than that of flight.

    Args:
        orbit: The simulated one.
        moment: In true UTC.

    Returns:
        The state on axes that turn with the Earth.
    """
    raise NotImplementedError


def published_orbit_data(orbit: TrueOrbit, epoch_at: Seconds) -> OrbitData:
    """Describe the true orbit the way that the ground would receive it.

    Args:
        orbit: The simulated one.
        epoch_at: The moment that the elements are made for. An early one simulates old data.

    Returns:
        Two valid lines, as inexact as published ones.
    """
    raise NotImplementedError
