"""Where the station is, how it is turned, and the orbit data that predicts it."""

import math
import re
from dataclasses import dataclass
from itertools import pairwise

from pact.common.contracts.units import Meters, MetersPerSecond, Seconds, Unitless

STATION = "25544"
LINE = re.compile(r"[ -~]{69}")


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
    """How the station is turned away from flying level, as a unit quaternion.

    It turns a vector given on the axes of the station (forward, starboard, down) into the same
    vector on level axes: down points to the center of the Earth, starboard is down x `Velocity`,
    and forward is starboard x down. Forward therefore lies up to 0.12 degrees from ram. The same
    quaternion with every sign changed means the same.

    For a turn by `yaw`, then `pitch`, then `roll`, each about the axes that the last turn left, it
    is the product of the three quaternions in this order. Positive yaw turns the nose to
    starboard, positive pitch lifts it, and positive roll lowers the starboard side.

    Attributes:
        w: The cosine of half the angle.
        x: The forward part of the axis, times the sine of half the angle.
        y: The starboard part.
        z: The downward part.
    """

    w: Unitless
    x: Unitless
    y: Unitless
    z: Unitless

    def __post_init__(self) -> None:
        """Refuse numbers that describe no turn.

        Raises:
            ValueError: If the length is off from 1 by more than 1e-6.
        """
        length = math.hypot(self.w, self.x, self.y, self.z)
        if not math.isclose(length, 1, rel_tol=0, abs_tol=1e-6):
            raise ValueError(f"a quaternion with the length {length} is no attitude")


@dataclass(frozen=True, slots=True, kw_only=True)
class PlannedAttitude:
    """How the station will be turned at one moment.

    Attributes:
        valid_at: In UTC.
        attitude: At that moment.
    """

    valid_at: Seconds
    attitude: Attitude


@dataclass(frozen=True, slots=True, kw_only=True)
class AttitudePlan:
    """The present attitude of the station and the ones to come (TRK-018).

    Between two points, the station turns evenly, by the shorter way.

    Attributes:
        made_at: When the ground made the plan, in UTC.
        points: At least one, in the order of their times. The first holds from its time on.
    """

    made_at: Seconds
    points: tuple[PlannedAttitude, ...]

    def __post_init__(self) -> None:
        """Refuse a plan that cannot be followed.

        Raises:
            ValueError: If there is no point, or their times do not rise.
        """
        times = [point.valid_at for point in self.points]
        if not times or not all(first < then for first, then in pairwise(times)):
            raise ValueError("a plan needs at least one point, and times that rise")


@dataclass(frozen=True, slots=True, kw_only=True)
class StationState:
    """Everything about the station that decides where the cameras look.

    Attributes:
        valid_at: The moment described.
        position: The station's center of mass.
        velocity: Its direction gives ram (TRK-011).
        attitude: How the station is turned. The payload knows it from an `AttitudePlan` (TRK-018).
    """

    valid_at: Seconds
    position: Position
    velocity: Velocity
    attitude: Attitude


def _line(text: str, number: str) -> str:
    """Check one line of a two-line element set, and return it unchanged."""
    if not LINE.fullmatch(text):
        raise ValueError(f"line {number} of the orbit data has {len(text)} characters, not 69")
    if text[0] != number or text[2:7] != STATION:
        raise ValueError(f"this is not line {number} for the station: {text}")
    total = sum(
        1 if letter == "-" else int(letter) for letter in text[:68] if letter in "-123456789"
    )
    if str(total % 10) != text[68]:
        raise ValueError(f"line {number} of the orbit data is damaged: {text}")
    return text


def read_orbit_data(text: str) -> OrbitData:
    """Check a published two-line element set and take it over.

    Args:
        text: Two lines, or three if the station's name comes first.

    Returns:
        The two lines without the name, and the epoch they contain.

    Raises:
        ValueError: If a line has the wrong length or checksum, or describes another satellite.
    """
    lines = text.splitlines()
    if len(lines) not in {2, 3}:
        raise ValueError(f"orbit data has 2 lines, or 3 with a name, not {len(lines)}")
    first, second = _line(lines[-2], "1"), _line(lines[-1], "2")
    years = (int(first[18:20]) - 57) % 100 - 13
    days = 365 * years + (years + 1) // 4 + float(first[20:32]) - 1
    return OrbitData(first_line=first, second_line=second, epoch_at=Seconds(days * 86400))
