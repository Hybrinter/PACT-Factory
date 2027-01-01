"""Where the station and the experiment truly are, replayed from records (SIM-007, SIM-009)."""

from dataclasses import dataclass
from importlib import resources

import numpy as np
import satkit

from pact.bench.world.attitude import recorded_turns, turned_by
from pact.bench.world.flight_records import (
    ElementSet,
    RecordedAttitude,
    RecordedOrbit,
    read_attitude,
    read_element_sets,
    read_orbit,
)
from pact.bench.world.propagation import DAY, day_states
from pact.common.contracts.orbit import Attitude, Position, StationState, Velocity
from pact.common.contracts.units import Degrees, Meters, MetersPerSecond, Seconds

MOUNT_PITCH_DEGREES = 7.99
MOUNT_ERROR_LIMIT_DEGREES = 0.5


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TrueOrbit:
    """How the station really flew, from February to July 2026.

    Attributes:
        flight: What moves it. Its first and last day are margins, and not replayed.
        attitude: How it was turned.
        element_sets: What Space-Track published about it. The simulated truth does not use them.
    """

    flight: RecordedOrbit
    attitude: RecordedAttitude
    element_sets: tuple[ElementSet, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class MountError:
    """How far the experiment is turned from where it should be on the station (SIM-011).

    First by yaw, then by pitch and roll, each about the axes that the last turn left.

    Attributes:
        yaw: Positive turns its front to starboard.
        pitch: Positive lifts its front.
        roll: Positive lowers its starboard side.
    """

    yaw: Degrees
    pitch: Degrees
    roll: Degrees

    def __post_init__(self) -> None:
        """Refuse an error that no mount can have.

        Raises:
            ValueError: If an angle is more than half a degree.
        """
        largest = Degrees(MOUNT_ERROR_LIMIT_DEGREES)
        if not all(abs(angle) <= largest for angle in (self.yaw, self.pitch, self.roll)):
            raise ValueError(f"no mount is off by more than {largest} degrees: {self}")


@dataclass(frozen=True, slots=True, kw_only=True)
class ExperimentState:
    """What decides where the cameras look, apart from the gimbal.

    Attributes:
        station: Its true state. The experiment is some tens of meters away, which is left out.
        attitude: How the experiment is turned, mount included. As that of the station, but it turns
            vectors given on the axes of the experiment. Its cameras look along (sin a, 0, cos a)
            there, where a is the angle off nadir.
    """

    station: StationState
    attitude: Attitude


def replayed_orbit() -> TrueOrbit:
    """Load the records of the real flight.

    Returns:
        The flight from 1 February to 1 August 2026, 0:00 UTC.
    """
    records = resources.files("pact.bench.world") / "records"
    return TrueOrbit(
        flight=read_orbit((records / "orbit.csv").read_bytes().decode()),
        attitude=read_attitude((records / "attitude.csv").read_bytes().decode()),
        element_sets=read_element_sets((records / "elements.csv").read_bytes().decode()),
    )


def replayed_period(orbit: TrueOrbit) -> tuple[Seconds, Seconds]:
    """Tell for which moments the simulator knows the truth.

    Args:
        orbit: The replayed one.

    Returns:
        The first and the last moment in true UTC, one day inside the recorded flight.
    """
    first = orbit.flight.starts_at + Seconds(DAY)
    return first, first + Seconds((len(orbit.flight.states) - 2) * DAY)


def true_state(orbit: TrueOrbit, moment: Seconds) -> StationState:
    """Compute where the station really was, by a method other than that of flight.

    Args:
        orbit: The replayed one.
        moment: In true UTC.

    Returns:
        The state on axes that turn with the Earth.

    Raises:
        ValueError: If the moment lies outside the replayed days.
    """
    first, last = replayed_period(orbit)
    if not first <= moment <= last:
        raise ValueError(f"nothing is replayed at {moment:.0f}, only {first:.0f} to {last:.0f}")
    since = float(moment - orbit.flight.starts_at)
    at = np.array([float(moment)])
    (state,) = day_states(orbit.flight, int(since // DAY), at)
    turn = satkit.frametransform.qgcrf2itrf(satkit.time.from_unixtime(float(moment)))
    place, speed = turn * state[:3], turn * state[3:]
    w, x, y, z = recorded_turns(orbit.attitude, at)[0].tolist()
    return StationState(
        valid_at=moment,
        position=Position(x=Meters(place[0]), y=Meters(place[1]), z=Meters(place[2])),
        velocity=Velocity(
            x=MetersPerSecond(speed[0]), y=MetersPerSecond(speed[1]), z=MetersPerSecond(speed[2])
        ),
        attitude=Attitude(w=w, x=x, y=y, z=z),
    )


def experiment_state(orbit: TrueOrbit, mount_error: MountError, moment: Seconds) -> ExperimentState:
    """Compute where the experiment really is and how it is turned.

    Args:
        orbit: The replayed one.
        mount_error: On top of the 7.99 degrees by which the mount lifts its front.
        moment: In true UTC.

    Returns:
        The state of the station, and the attitude of the experiment.

    Raises:
        ValueError: If the moment lies outside the replayed days.
    """
    station = true_state(orbit, moment)
    turn = turned_by(station.attitude, Degrees(0), Degrees(MOUNT_PITCH_DEGREES), Degrees(0))
    turn = turned_by(turn, mount_error.yaw, mount_error.pitch, mount_error.roll)
    return ExperimentState(station=station, attitude=turn)
