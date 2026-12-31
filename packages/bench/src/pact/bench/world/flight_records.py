"""What is stored about the station's real flight, February to July 2026, and its form as text.

`pact.bench.replay` made the files in the folder `records`, which also names their sources
(SIM-007 to SIM-009). Times are seconds since 1970 in UTC.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pact.common.contracts.orbit import OrbitData, read_orbit_data
from pact.common.contracts.units import MetersPerSecond, Seconds, Unitless


@dataclass(frozen=True, slots=True, kw_only=True)
class Push:
    """A steady push on the station: a reboost, or what a large turn does to it.

    Attributes:
        starts_at: Its first moment.
        ends_at: Its last moment.
        radial: How much faster it makes the station away from the Earth.
        along: The same in the direction of flight.
        across: The same towards port, at a right angle to the orbit.
    """

    starts_at: Seconds
    ends_at: Seconds
    radial: MetersPerSecond
    along: MetersPerSecond
    across: MetersPerSecond


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class RecordedOrbit:
    """All that is needed to compute the flight again. Each day begins anew at midnight.

    Attributes:
        seed: Chose the measured positions that were withheld from the fit (SIM-013).
        sunlight: How strongly sunlight pushes: coefficient x area / mass, in m2/kg.
        starts_at: The midnight at which the first day begins.
        states: One row for each midnight: x, y, z in m and their speeds in m/s, on GCRF axes.
        drag: One row for each day: coefficient x area / mass in m2/kg, for each six hours.
        pushes: In the order of their times.
    """

    seed: int
    sunlight: Unitless
    starts_at: Seconds
    states: NDArray[np.float64]
    drag: NDArray[np.float64]
    pushes: tuple[Push, ...]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class RecordedAttitude:
    """How the station was turned. Between two moments, it turned evenly, by the shorter way.

    Attributes:
        moments: Seconds since 1970, rising.
        turns: One row for each moment: w, x, y, z of the quaternion that `Attitude` describes.
        is_unseen: For each moment, whether nothing was recorded between it and the next.
    """

    moments: NDArray[np.float64]
    turns: NDArray[np.float64]
    is_unseen: NDArray[np.bool_]


@dataclass(frozen=True, slots=True, kw_only=True)
class ElementSet:
    """One of the element sets (TLEs) of the station that Space-Track published.

    Attributes:
        created_at: When it came out. Nobody on the ground knew it before.
        number: Space-Track's own, which rises.
        orbit: Its two lines.
    """

    created_at: Seconds
    number: int
    orbit: OrbitData


def write_orbit(orbit: RecordedOrbit) -> str:
    """Write an orbit down, rounded to 0.1 mm and 0.1 um/s.

    Args:
        orbit: What the fit has found.

    Returns:
        One line for each number, day and push, which starts with what it is.
    """
    days = zip(orbit.states.tolist(), orbit.drag.tolist(), strict=True)
    lines = [f"seed,{orbit.seed}", f"sunlight,{orbit.sunlight:.7f}", f"start,{orbit.starts_at:.0f}"]
    lines += [
        ",".join(
            ["day"]
            + [f"{value:.4f}" for value in state[:3]]
            + [f"{value:.7f}" for value in state[3:] + drag]
        )
        for state, drag in days
    ]
    lines += [
        f"push,{push.starts_at:.0f},{push.ends_at:.0f},"
        f"{push.radial:.6f},{push.along:.6f},{push.across:.6f}"
        for push in orbit.pushes
    ]
    return "\n".join(lines) + "\n"


def read_orbit(text: str) -> RecordedOrbit:
    """Take over what `write_orbit` wrote.

    Args:
        text: The whole file.

    Returns:
        The orbit; writing it down again gives the same text.

    Raises:
        ValueError: If a line is unknown, missing or damaged.
    """
    rows: dict[str, list[list[str]]] = {
        name: [] for name in ("seed", "sunlight", "start", "day", "push")
    }
    for line in text.splitlines():
        name, *values = line.split(",")
        if name not in rows:
            raise ValueError(f"unknown line in the recorded orbit: {line}")
        rows[name].append(values)
    ((seed,),), ((sunlight,),), ((start,),) = rows["seed"], rows["sunlight"], rows["start"]
    days = np.array(rows["day"], dtype=np.float64)
    if days.shape != (len(days), 10):
        raise ValueError("each day of the recorded orbit needs a state and four drag factors")
    pushes = [[float(value) for value in values] for values in rows["push"]]
    return RecordedOrbit(
        seed=int(seed),
        sunlight=float(sunlight),
        starts_at=Seconds(float(start)),
        states=days[:, :6],
        drag=days[:, 6:],
        pushes=tuple(
            Push(
                starts_at=Seconds(starts_at),
                ends_at=Seconds(ends_at),
                radial=MetersPerSecond(radial),
                along=MetersPerSecond(along),
                across=MetersPerSecond(across),
            )
            for starts_at, ends_at, radial, along, across in pushes
        ),
    )


def write_attitude(attitude: RecordedAttitude) -> str:
    """Write the attitude down, with 1 ms and eight decimals, so that lengths stay 1.

    Args:
        attitude: Already thinned out.

    Returns:
        One line for each moment: the time, w, x, y, z, and 1 if nothing is known until the next.
    """
    rows = zip(
        attitude.moments.tolist(), attitude.turns.tolist(), attitude.is_unseen.tolist(), strict=True
    )
    return "".join(
        f"{moment:.3f},{w:.8f},{x:.8f},{y:.8f},{z:.8f},{is_unseen:d}\n"
        for moment, (w, x, y, z), is_unseen in rows
    )


def read_attitude(text: str) -> RecordedAttitude:
    """Take over what `write_attitude` wrote.

    Args:
        text: The whole file.

    Returns:
        The attitude; writing it down again gives the same text.

    Raises:
        ValueError: If a line is damaged, the times do not rise, or there are none.
    """
    rows = np.array([line.split(",") for line in text.splitlines()], dtype=np.float64)
    if rows.shape != (len(rows), 6) or not (np.diff(rows[:, 0]) > 0).all():
        raise ValueError("the recorded attitude needs six numbers in each line, and rising times")
    return RecordedAttitude(moments=rows[:, 0], turns=rows[:, 1:5], is_unseen=rows[:, 5] == 1)


def write_element_sets(sets: tuple[ElementSet, ...]) -> str:
    """Put the lines of USSPACECOM into a file, unchanged.

    Args:
        sets: In the order in which they came out.

    Returns:
        One line for each: when it came out, its number and its two lines.
    """
    return "".join(
        f"{one.created_at:.0f},{one.number},{one.orbit.first_line},{one.orbit.second_line}\n"
        for one in sets
    )


def read_element_sets(text: str) -> tuple[ElementSet, ...]:
    """Take over what `write_element_sets` wrote.

    Args:
        text: The whole file.

    Returns:
        The element sets, in the same order.

    Raises:
        ValueError: If a line is damaged, or came out before the one above it.
    """
    rows = [line.split(",") for line in text.splitlines()]
    sets = tuple(
        ElementSet(
            created_at=Seconds(float(created_at)),
            number=int(number),
            orbit=read_orbit_data(f"{first}\n{second}"),
        )
        for created_at, number, first, second in rows
    )
    times = [one.created_at for one in sets]
    if times != sorted(times):
        raise ValueError("the element sets are not in the order in which they came out")
    return sets
