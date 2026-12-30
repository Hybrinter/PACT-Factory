"""Where the station is, how our experiment on it is turned, and the orbit data that predicts it."""

from dataclasses import dataclass

from pact.common.contracts.units import Meters, MetersPerSecond, Radians, Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class OrbitData:
    """A two-line element set for the station, as published.

    Attributes:
        first_line: The 69 characters that start with "1", unchanged.
        second_line: The 69 characters that start with "2", unchanged.
        epoch_at: The moment it describes. Predictions get worse with the time since then.
    """

    first_line: str
    second_line: str
    epoch_at: Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class Position:
    """A point relative to the center of the Earth, on axes that turn with the Earth.

    Attributes:
        x: Towards the equator at longitude 0.
        y: Towards the equator at 90 degrees east.
        z: Towards the north pole.
    """

    x: Meters
    y: Meters
    z: Meters


@dataclass(frozen=True, slots=True, kw_only=True)
class Velocity:
    """Motion along the orbit, on the axes of `Position` as they lie at that moment.

    The turning of the Earth is left out: a satellite that stays above one place has a velocity.

    Attributes:
        x: Towards the equator at longitude 0.
        y: Towards the equator at 90 degrees east.
        z: Towards the north pole.
    """

    x: MetersPerSecond
    y: MetersPerSecond
    z: MetersPerSecond


@dataclass(frozen=True, slots=True, kw_only=True)
class Attitude:
    """How our experiment is turned away from flying level.

    Level means: down to the center of the Earth, right to starboard, square to the orbit, and
    forward square to both. So forward is the level part of `Velocity`, which climbs or sinks by up
    to about 0.1 degrees. Turn by `yaw`, then `pitch`, then `roll`, each about the axes that the
    last turn left.

    Attributes:
        yaw: About the down axis; positive turns the nose to starboard.
        pitch: About the starboard axis; positive lifts the nose.
        roll: About the forward axis; positive lowers the starboard side.
    """

    yaw: Radians
    pitch: Radians
    roll: Radians


@dataclass(frozen=True, slots=True, kw_only=True)
class StationState:
    """Everything about the station that decides where the cameras look.

    Attributes:
        valid_at: The moment described.
        position: The station's center of mass.
        velocity: Its direction gives ram (TRK-011).
        attitude: How our experiment is turned, which includes the fixed turn of the mount. Its
            source on board is still open (TRK-004).
    """

    valid_at: Seconds
    position: Position
    velocity: Velocity
    attitude: Attitude


def read_orbit_data(text: str) -> OrbitData:
    """Check a published two-line element set and take it over.

    Args:
        text: Two lines, or three if the station's name comes first.

    Returns:
        The two lines without the name, and the epoch they contain.

    Raises:
        ValueError: If a line has the wrong length or checksum, or describes another satellite.
    """
    raise NotImplementedError
