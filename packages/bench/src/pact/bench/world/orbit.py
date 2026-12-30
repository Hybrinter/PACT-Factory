"""Where the station truly is. Checked against published data, never against flight (SIM-001).

The simulated station repeats the real flight from February to July 2026 (SIM-006). `satkit`
computes it from the gravity of the uneven Earth, the Sun, the Moon and the tides, the drag in the
air of that day, and the reboosts (SIM-007). The files in `flown/` hold what was measured then.

Every mission stops the computation at the same moments, so that all of them follow one flight. That
is why `fly` begins with the part before the mission.

Stretches longer than `_LONG` are computed in even steps, which gives the same flight on every
computer. An integrator that chooses its steps can choose others if a processor rounds differently,
and ends up to a meter away. It computes the short stretches and the reboosts, where even steps are
too coarse.

Only this module uses `satkit`. It keeps the measured data in tables that the whole process shares,
so nothing else may fill them.

`_SHORTEST` keeps the states apart: `satkit` counts time in microseconds, in which the station moves
by 8 mm, and that would spoil the speed between two states that are very close.

`_TYPICAL_DRAG` is the drag coefficient of the station times its area by its mass, in m^2/kg.
"""

import math
import tomllib
from bisect import bisect_right
from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from pathlib import Path

import numpy as np
import satkit
import satkit_data
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from pact.bench.world.attitude import true_attitude
from pact.common.contracts.orbit import OrbitData, Position, StationState, Velocity
from pact.common.contracts.units import (
    Meters,
    MetersPerSecond,
    RadiansPerSecond,
    Seconds,
    Unitless,
)

_FLOWN = Path(__file__).with_name("flown")
_STEP = Seconds(30.0)
_SHORTEST = Seconds(1.0)
_LONG = Seconds(1000.0)
_TYPICAL_DRAG = 0.0068
_EARTH_RATE = RadiansPerSecond(7.292115e-5)


@dataclass(frozen=True, slots=True, kw_only=True)
class TrueOrbit:
    """How the station flies during one mission.

    Attributes:
        states: At least two, in order of time and at most 31 seconds apart. Each attitude is
            that of our experiment, with the fixed turn of the mount in it.
    """

    states: tuple[StationState, ...]


class _Arc(BaseModel):
    """A part of the flight with one drag. Its start is given on the axes of the sky."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    starts_at: Seconds
    drag: Unitless
    position: tuple[Meters, Meters, Meters]
    velocity: tuple[MetersPerSecond, MetersPerSecond, MetersPerSecond]


class _Burn(BaseModel):
    """A reboost. `change` is what it adds to the velocity: up, forward and to port."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    starts_at: Seconds
    duration: Seconds
    change: tuple[MetersPerSecond, MetersPerSecond, MetersPerSecond]


class _Flight(BaseModel):
    """All of `flight.toml`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    starts_at: Seconds
    ends_at: Seconds
    arcs: tuple[_Arc, ...]
    burns: tuple[_Burn, ...]


@cache
def _flight() -> _Flight:
    """Read how the station flew, and give `satkit` the weather and Earth orientation of then."""
    satkit.utils.set_offline(True)
    satkit.utils.set_datadir(str(Path(satkit_data.__file__).with_name("data")))
    satkit.eop.init_from_bytes((_FLOWN / "earth_orientation.txt").read_bytes())
    satkit.spaceweather.init_from_bytes((_FLOWN / "weather.txt").read_bytes())
    return _Flight.model_validate(tomllib.loads((_FLOWN / "flight.toml").read_text("utf-8")))


def _forces(flight: _Flight, moment: Seconds) -> satkit.satproperties:
    """Look up the drag and the push of the engines that hold from a moment on."""
    arc = flight.arcs[bisect_right(flight.arcs, moment, key=lambda arc: arc.starts_at) - 1]
    pushes = [
        satkit.thrust.constant(
            [float(change) / float(burn.duration) for change in burn.change],
            satkit.time.from_unixtime(float(burn.starts_at) - 1),
            satkit.time.from_unixtime(float(burn.starts_at + burn.duration) + 1),
            frame=satkit.frame.RTN,
        )
        for burn in flight.burns
        if burn.starts_at <= moment < burn.starts_at + burn.duration
    ]
    return satkit.satproperties(cdaoverm=_TYPICAL_DRAG * arc.drag, thrusts=pushes)


def _settings(duration: Seconds) -> satkit.propsettings:
    """Choose how to compute a stretch of the flight."""
    settings = satkit.propsettings(
        gravity_degree=36,
        rel_error=1e-11,
        gj_step_seconds=float(_STEP),
        enable_interp=True,
    )
    if duration > _LONG:
        settings.integrator = satkit.integrator.gauss_jackson8
    return settings


def _on_earth(moment: Seconds, state: NDArray[np.float64]) -> StationState:
    """Turn position and velocity from the axes of the sky to those of the Earth."""
    turn = satkit.frametransform.qgcrf2itrf(satkit.time.from_unixtime(float(moment)))
    x, y, z = (turn * state[:3]).tolist()
    speed_x, speed_y, speed_z = (turn * state[3:]).tolist()
    return StationState(
        valid_at=moment,
        position=Position(x=Meters(x), y=Meters(y), z=Meters(z)),
        velocity=Velocity(
            x=MetersPerSecond(speed_x), y=MetersPerSecond(speed_y), z=MetersPerSecond(speed_z)
        ),
        attitude=true_attitude(moment),
    )


def fly(starts_at: Seconds, ends_at: Seconds) -> TrueOrbit:
    """Repeat a part of the real flight. A day takes about half a second to compute.

    Args:
        starts_at: The first moment of the mission, in true UTC.
        ends_at: The last one.

    Returns:
        The orbit from the first moment to the last.

    Raises:
        ValueError: If the mission does not lie within February to July 2026, or is shorter than a
            second.
    """
    flight = _flight()
    if not flight.starts_at <= starts_at <= ends_at - _SHORTEST <= flight.ends_at - _SHORTEST:
        raise ValueError(f"no flight of a second or more from {starts_at} to {ends_at}")
    arc = flight.arcs[bisect_right(flight.arcs, starts_at, key=lambda arc: arc.starts_at) - 1]
    changes = {after.starts_at for after in flight.arcs}
    changes |= {burn.starts_at for burn in flight.burns}
    changes |= {burn.starts_at + burn.duration for burn in flight.burns}
    edges = sorted(
        {arc.starts_at, ends_at}
        | {change for change in changes if arc.starts_at < change < ends_at}
    )
    sky = np.array([*arc.position, *arc.velocity], dtype=np.float64)
    states: list[StationState] = []
    for begin, end in pairwise(edges):
        path = satkit.propagate(
            sky,
            satkit.time.from_unixtime(float(begin)),
            satkit.time.from_unixtime(float(end)),
            propsettings=_settings(end - begin),
            satproperties=_forces(flight, begin),
        )
        if end > starts_at:
            first = max(begin, starts_at)
            duration = end - first
            count = math.ceil(duration / _STEP)
            moments = (first + duration * (step / count) for step in range(count))
            states += [
                _on_earth(
                    moment,
                    sky
                    if moment == begin
                    else path.interp(satkit.time.from_unixtime(float(moment))),
                )
                for moment in moments
            ]
        sky = path.state
    first, *others = states
    apart = [
        state for state in others if starts_at + _SHORTEST <= state.valid_at <= ends_at - _SHORTEST
    ]
    return TrueOrbit(states=(first, *apart, _on_earth(ends_at, sky)))


def _between(
    before: tuple[Meters, MetersPerSecond],
    after: tuple[Meters, MetersPerSecond],
    duration: Seconds,
    share: Unitless,
) -> tuple[Meters, MetersPerSecond]:
    """Find place and speed between two moments, along one axis, from those at both (Hermite)."""
    span = float(duration)
    rise = float(after[0] - before[0])
    first, last = float(before[1]) * span, float(after[1]) * span
    square, cube = 3 * rise - 2 * first - last, first + last - 2 * rise
    way = share * (first + share * (square + share * cube))
    speed = (first + share * (2 * square + share * 3 * cube)) / span
    return before[0] + Meters(way), MetersPerSecond(speed)


def _over_ground(state: StationState) -> Velocity:
    """Take the turning of the Earth into the velocity, so that it tells how the position moves."""
    turning = float(_EARTH_RATE)
    return Velocity(
        x=state.velocity.x + MetersPerSecond(turning * float(state.position.y)),
        y=state.velocity.y - MetersPerSecond(turning * float(state.position.x)),
        z=state.velocity.z,
    )


def true_state(orbit: TrueOrbit, moment: Seconds) -> StationState:
    """Tell where the station really is, by a method other than that of flight.

    Args:
        orbit: The simulated one.
        moment: In true UTC.

    Returns:
        The state on axes that turn with the Earth, a few centimeters from the computed orbit.

    Raises:
        ValueError: If the mission does not include this moment.
    """
    if not orbit.states[0].valid_at <= moment <= orbit.states[-1].valid_at:
        raise ValueError(f"the simulated station does not fly at {moment}")
    last = len(orbit.states) - 1
    following = bisect_right(orbit.states, moment, 1, last, key=lambda state: state.valid_at)
    before, after = orbit.states[following - 1], orbit.states[following]
    duration = after.valid_at - before.valid_at
    share = (moment - before.valid_at) / duration
    here, there = before.position, after.position
    leaving, arriving = _over_ground(before), _over_ground(after)
    x, x_speed = _between((here.x, leaving.x), (there.x, arriving.x), duration, share)
    y, y_speed = _between((here.y, leaving.y), (there.y, arriving.y), duration, share)
    z, z_speed = _between((here.z, leaving.z), (there.z, arriving.z), duration, share)
    turning = float(_EARTH_RATE)
    return StationState(
        valid_at=moment,
        position=Position(x=x, y=y, z=z),
        velocity=Velocity(
            x=x_speed - MetersPerSecond(turning * float(y)),
            y=y_speed + MetersPerSecond(turning * float(x)),
            z=z_speed,
        ),
        attitude=true_attitude(moment),
    )


def published_orbit_data(orbit: TrueOrbit, epoch_at: Seconds) -> OrbitData:
    """Describe the true orbit the way that the ground would receive it.

    Args:
        orbit: The simulated one.
        epoch_at: The moment that the elements are made for. An early one simulates old data.

    Returns:
        Two valid lines, as inexact as published ones.
    """
    raise NotImplementedError
