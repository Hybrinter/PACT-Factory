"""Fitting one unbroken orbit to positions of the station, over months (SIM-007).

Every day is flown by itself, together with small changes of all that is unknown. The days are then
joined: how much the first state, the drag, the pushes and the sunlight have to change is one least
squares problem, in which the state at each midnight follows from the day before.
"""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from pact.bench.replay.samples import RunAll, misses, one_by_one, orbit_axes
from pact.bench.world.flight_records import RecordedOrbit, read_orbit, write_orbit
from pact.bench.world.propagation import DAY, day_states
from pact.common.contracts.units import Meters, MetersPerSecond, Unitless

LEAST_DRAG, MOST_DRAG = 2e-4, 0.03
MOST_SUNLIGHT = 0.02
DRAG_STEP = 6e-4
FAR_OUT = 5.0
ROUNDS_BEFORE_DROPPING = 4
MOST_ROUNDS = 16
MOST_STEPS = 10_000
LARGEST_JOIN = 0.2
STATE_STEPS = np.array([3.0, 3.0, 3.0, 3e-3, 3e-3, 3e-3])
DRAG_CHANGE, GAIN_CHANGE, SUNLIGHT_CHANGE = 5e-4, 5e-3, 2e-3


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Evidence:
    """The positions to which the orbit is fitted, and what is believed beforehand.

    Attributes:
        moments: Seconds since 1970 in UTC, rising.
        points: One row for each moment: x, y, z in m on GCRF axes.
        scatter: For each, how far it may be off upwards, along the orbit and across it, in m
            (1 sigma).
        is_measured: For each, whether MAXI measured it. Otherwise, NASA expected it.
        gain_doubt: For each push, how far its radial, along and across gain may differ from the
            first guess, in m/s (1 sigma).
        drag_doubt: The same for every drag factor, in m2/kg; infinite if nothing is known.
        sunlight_doubt: The same for the sunlight factor.
    """

    moments: NDArray[np.float64]
    points: NDArray[np.float64]
    scatter: NDArray[np.float64]
    is_measured: NDArray[np.bool_]
    gain_doubt: NDArray[np.float64]
    drag_doubt: Unitless
    sunlight_doubt: Unitless


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Fit:
    """What `fit_orbit` found.

    Attributes:
        orbit: As it is stored, with rounded numbers.
        evidence: What the fit saw.
        is_dropped: For each position, whether it lay too far off to count.
        largest_join: How far a day ends from where the next one begins.
        largest_speed_join: The same for the speed.
    """

    orbit: RecordedOrbit
    evidence: Evidence
    is_dropped: NDArray[np.bool_]
    largest_join: Meters
    largest_speed_join: MetersPerSecond


type DayFlight = tuple[NDArray[np.float64], NDArray[np.float64]]
type DayTask = tuple[RecordedOrbit, int, NDArray[np.float64]]


def _moved(orbit: RecordedOrbit, change: NDArray[np.float64]) -> RecordedOrbit:
    """Change drag, pushes and sunlight by some steps each. The first six are those of a state."""
    drag = orbit.drag + DRAG_CHANGE * change[6 : 6 + orbit.drag.size].reshape(orbit.drag.shape)
    gains = GAIN_CHANGE * change[6 + orbit.drag.size : -1].reshape(-1, 3)
    pushes = tuple(
        replace(
            push,
            radial=push.radial + MetersPerSecond(radial),
            along=push.along + MetersPerSecond(along),
            across=push.across + MetersPerSecond(across),
        )
        for push, (radial, along, across) in zip(orbit.pushes, gains.tolist(), strict=True)
    )
    sunlight = orbit.sunlight + SUNLIGHT_CHANGE * float(change[-1])
    return replace(orbit, drag=drag, pushes=pushes, sunlight=sunlight)


def _unknowns_of(orbit: RecordedOrbit, day: int) -> list[int]:
    """List the places of the unknowns, other than the state, that act on one day."""
    begin = float(orbit.starts_at) + day * DAY
    drags = np.repeat(np.arange(len(orbit.states)) == day, 4)
    pushes = [
        float(push.starts_at) < begin + DAY and float(push.ends_at) > begin for push in orbit.pushes
    ]
    acts = np.concatenate([drags, np.repeat(np.array(pushes, dtype=np.bool_), 3), [True]])
    return (6 + np.nonzero(acts)[0]).tolist()


def _fly_day(task: DayTask) -> DayFlight:
    """Fly one day, and again for small changes of each unknown that acts on it.

    States are changed both ways, as the curved orbit makes the effect uneven.

    Args:
        task: The orbit, the day counted from 0, and the moments of interest in it.

    Returns:
        The states at these moments and at the midnight that follows, one in each row. And how much
        each of these numbers changes with a step in each number of the first state, in each of the
        day's four drag factors, in the gains of its pushes, and in sunlight.
    """
    orbit, day, moments = task
    moments = np.append(moments, float(orbit.starts_at) + (day + 1) * DAY)
    states = day_states(orbit, day, moments)
    slopes = np.zeros((*states.shape, 6))
    for number, step in enumerate(STATE_STEPS):
        for sign in (1, -1):
            begun = orbit.states.copy()
            begun[day, number] += sign * step
            flown = day_states(replace(orbit, states=begun), day, moments)
            slopes[:, :, number] += sign * flown / 2
    count = 7 + orbit.drag.size + 3 * len(orbit.pushes)
    others = [
        day_states(_moved(orbit, np.eye(1, count, unknown)[0]), day, moments) - states
        for unknown in _unknowns_of(orbit, day)
    ]
    return states, np.concatenate([slopes, np.stack(others, axis=2)], axis=2)


def _beliefs(orbit: RecordedOrbit, first: RecordedOrbit, evidence: Evidence) -> NDArray[np.float64]:
    """Write what is believed beforehand as equations: what each unknown counts, then the result."""
    drags, gains = orbit.drag.size, 3 * len(orbit.pushes)
    smooth = np.zeros((drags - 1, 7 + drags + gains + 1))
    weight = DRAG_CHANGE / DRAG_STEP
    rows = np.arange(drags - 1)
    smooth[rows, 6 + rows], smooth[rows, 7 + rows] = -weight, weight
    smooth[:, -1] = -np.diff(orbit.drag.ravel()) / DRAG_STEP
    level = np.zeros((drags, smooth.shape[1]))
    level[:, 6 : 6 + drags] = np.eye(drags) * DRAG_CHANGE / evidence.drag_doubt
    level[:, -1] = (first.drag - orbit.drag).ravel() / evidence.drag_doubt
    pushed = np.zeros((gains, smooth.shape[1]))
    pushed[:, 6 + drags : 6 + drags + gains] = np.diag(GAIN_CHANGE / evidence.gain_doubt.ravel())
    differences = [
        [
            float(old.radial - new.radial),
            float(old.along - new.along),
            float(old.across - new.across),
        ]
        for old, new in zip(first.pushes, orbit.pushes, strict=True)
    ]
    pushed[:, -1] = (np.reshape(differences, (-1, 3)) / evidence.gain_doubt).ravel()
    lit = np.zeros((1, smooth.shape[1]))
    lit[0, -2:] = SUNLIGHT_CHANGE, first.sunlight - orbit.sunlight
    return np.vstack([smooth, level, pushed, lit / evidence.sunlight_doubt])


def _within_bounds(
    triangle: NDArray[np.float64], least: NDArray[np.float64], most: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Solve the equations as well as the bounds allow.

    Each step goes towards the best solution, but only up to the first bound in its way. What lies
    there is held, until nothing else is left to gain and it wants to return.
    """
    slopes, right = triangle[:, :-1], triangle[:, -1]
    solved = np.clip(np.zeros(len(least)), least, most)
    is_free = np.ones(len(least), dtype=np.bool_)
    for _ in range(MOST_STEPS):
        wanted = solved.copy()
        rest = right - slopes[:, ~is_free] @ solved[~is_free]
        wanted[is_free] = np.linalg.lstsq(slopes[:, is_free], rest, rcond=1e-15)[0]
        nearest = np.clip(wanted, least, most)
        beyond = np.nonzero(nearest != wanted)[0]
        if len(beyond):
            way = wanted - solved
            shares = (nearest - solved)[beyond] / way[beyond]
            first = beyond[shares.argmin()]
            solved = np.clip(solved + shares.min() * way, least, most)
            solved[first] = nearest[first]
            is_free[first] = False
            continue
        solved = wanted
        pull = slopes.T @ (right - slopes @ solved)
        gain = np.where(is_free, 0, np.where(solved == least, pull, -pull))
        if gain.max() <= 0:
            break
        is_free[gain.argmax()] = True
    return solved


def _improved(
    orbit: RecordedOrbit,
    flights: list[DayFlight],
    parts: list[NDArray[np.int64]],
    beliefs: NDArray[np.float64],
    evidence: Evidence,
) -> RecordedOrbit:
    """Join all days, and move every unknown to where the positions want it."""
    count, equations = beliefs.shape[1] - 1, beliefs
    chain, shift = np.eye(6, count), np.zeros(6)
    chains = []
    for day, ((states, slopes), part) in enumerate(zip(flights, parts, strict=True)):
        chains.append((chain, shift))
        moved = slopes[:, :, :6] @ chain
        moved[:, :, _unknowns_of(orbit, day)] += slopes[:, :, 6:]
        weights = orbit_axes(states[:-1]) / evidence.scatter[part][:, :, None]
        left = weights @ moved[:-1, :3]
        right = misses(states[:-1], evidence.points[part]) / evidence.scatter[part]
        right = right - np.einsum("nij,njk,k->ni", weights, slopes[:-1, :3, :6], shift)
        rows = np.column_stack([left.reshape(-1, count), right.ravel()])
        equations = np.linalg.qr(np.vstack([equations, rows]), mode="r")
        shift = slopes[-1, :, :6] @ shift / STATE_STEPS
        if day + 1 < len(orbit.states):
            shift = shift + (states[-1] - orbit.states[day + 1]) / STATE_STEPS
        chain = moved[-1] / STATE_STEPS[:, None]
    least, most = np.full(count, -np.inf), np.full(count, np.inf)
    drags = slice(6, 6 + orbit.drag.size)
    least[drags] = (LEAST_DRAG - orbit.drag.ravel()) / DRAG_CHANGE
    most[drags] = (MOST_DRAG - orbit.drag.ravel()) / DRAG_CHANGE
    least[-1] = -orbit.sunlight / SUNLIGHT_CHANGE
    most[-1] = (MOST_SUNLIGHT - orbit.sunlight) / SUNLIGHT_CHANGE
    solved = _within_bounds(equations[:count], least, most)
    begun = [
        state + STATE_STEPS * (chain @ solved + shift)
        for state, (chain, shift) in zip(orbit.states, chains, strict=True)
    ]
    return _moved(replace(orbit, states=np.array(begun)), solved)


def _rounded(orbit: RecordedOrbit) -> RecordedOrbit:
    """Give the orbit as it will be read from its file."""
    return read_orbit(write_orbit(orbit))


def fit_orbit(first: RecordedOrbit, evidence: Evidence, run_all: RunAll = one_by_one) -> Fit:
    """Change an orbit until its days join and it is as near to the positions as it can be.

    After four rounds, positions that are more than five times as far off as expected are dropped.

    Args:
        first: A guess whose midnights are a few kilometers off at most.
        evidence: Positions within its days.
        run_all: Applies a function to every task, in order; for example side by side.

    Returns:
        The orbit, whose days join within 0.2 m and 0.2 mm/s after its numbers were rounded.

    Raises:
        ValueError: If a position lies outside the days, if the days do not join after 16 rounds, or
            if the best sunlight factor lies at a bound.
    """
    days = np.floor((evidence.moments - float(first.starts_at)) / DAY).astype(np.int64)
    if len(days) and not 0 <= days.min() <= days.max() < len(first.states):
        raise ValueError("a position lies outside the days of the orbit")
    parts = [np.nonzero(days == day)[0] for day in range(len(first.states))]
    is_dropped, used = np.zeros(len(days), dtype=np.bool_), evidence
    orbit = _rounded(first)
    for number in range(MOST_ROUNDS):
        flights = list(
            run_all(_fly_day, [(orbit, n, evidence.moments[part]) for n, part in enumerate(parts)])
        )
        gaps = np.array([f[0][-1] - s for f, s in zip(flights, orbit.states[1:], strict=False)])
        gaps = gaps.reshape(-1, 6)
        places = float(np.linalg.norm(gaps[:, :3], axis=1).max(initial=0))
        speeds = float(np.linalg.norm(gaps[:, 3:], axis=1).max(initial=0))
        if (
            number > ROUNDS_BEFORE_DROPPING
            and places <= LARGEST_JOIN
            and speeds <= LARGEST_JOIN / 1e3
        ):
            if not 0 < orbit.sunlight < MOST_SUNLIGHT:
                raise ValueError(f"the sunlight factor {orbit.sunlight} lies at a bound")
            return Fit(
                orbit=orbit,
                evidence=evidence,
                is_dropped=is_dropped,
                largest_join=Meters(places),
                largest_speed_join=MetersPerSecond(speeds),
            )
        if number == ROUNDS_BEFORE_DROPPING:
            flown = np.vstack([states[:-1] for states, _ in flights])
            order = np.concatenate(parts)
            off = misses(flown, evidence.points[order]) / evidence.scatter[order]
            is_dropped[order] = np.linalg.norm(off, axis=1) >= FAR_OUT
            scatter = np.where(is_dropped[:, None], np.inf, evidence.scatter)
            used = replace(evidence, scatter=scatter)
        beliefs = _beliefs(orbit, first, evidence)
        orbit = _rounded(_improved(orbit, flights, parts, beliefs, used))
    raise ValueError(f"the days do not join after {MOST_ROUNDS} rounds")
