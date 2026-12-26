"""Predicting where the station is from the orbit data that the ground uploads."""

from pact.common.contracts.orbit import Attitude, OrbitData, StationState
from pact.common.contracts.units import Seconds


def predict(orbit: OrbitData, attitude: Attitude, moment: Seconds) -> StationState:
    """Compute the station's place and motion with the SGP4 model, which the data is made for.

    Args:
        orbit: The newest that has arrived.
        attitude: Taken over unchanged. Where it comes from is still open (TRK-004).
        moment: In UTC, before or after the epoch of `orbit`.

    Returns:
        The state on axes that turn with the Earth.

    Raises:
        ValueError: If the model has no solution, for example far away from the epoch.
    """
    raise NotImplementedError


def too_old(orbit: OrbitData, moment: Seconds, oldest: Seconds) -> bool:
    """Tell whether to warn the ground that pointing may suffer (TRK-003).

    Args:
        orbit: In use at the moment.
        moment: The present, in UTC.
        oldest: The greatest age that needs no warning.

    Returns:
        True if the epoch lies further back than `oldest`, or in the future.
    """
    raise NotImplementedError
