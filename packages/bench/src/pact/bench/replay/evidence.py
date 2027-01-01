"""Choosing the positions for the fit, and those that judge it (SIM-007, SIM-013).

How strong each of the `REBOOSTS` was is a first guess, from the height that it gained.
"""

import numpy as np
from numpy.typing import NDArray

from pact.bench.replay.fit import Evidence
from pact.bench.replay.nasa import USED_SECONDS, Forecast
from pact.bench.replay.samples import Samples
from pact.bench.world.flight_records import Push, RecordedOrbit
from pact.common.contracts.units import MetersPerSecond, Seconds

DAY = 86400.0
HOUR = 3600.0
WITHHELD = 600.0
LAST_MINUTE = 50
AROUND = 900.0
FORECAST_EVERY = 960.0
NEAR = 120.0
MEASURED_EVERY = 300.0
MEASURED_SCATTER = (60.0, 200.0, 60.0)
REBOOST_DOUBT = (1e-4, 5e-4, 1e-4)
TURN_DOUBT = (1e-4, 1e-4, 1e-4)


REBOOSTS = tuple(
    Push(
        starts_at=Seconds(starts_at),
        ends_at=Seconds(starts_at + seconds),
        radial=MetersPerSecond(0),
        along=MetersPerSecond(acceleration * seconds),
        across=MetersPerSecond(0),
    )
    for starts_at, seconds, acceleration in (
        (1771462650, 650, 1.45e-3),
        (1773421110, 610, 1.00e-3),
        (1776306860, 290, 0.84e-3),
        (1781067620, 500, 1.79e-3),
        (1782938960, 570, 1.90e-3),
    )
)


def is_withheld(orbit: RecordedOrbit, moments: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Find the positions of MAXI that judge the orbit, and that its fit never saw.

    They are ten minutes at random out of every hour, as the seed decides. A quarter of an hour on
    either side of a push is never withheld, because its time was read from these positions.

    Args:
        orbit: Its seed, days and pushes count.
        moments: Seconds since 1970 in UTC, within the days of the orbit.

    Returns:
        For each moment, whether it is withheld.
    """
    since = moments - float(orbit.starts_at)
    hours = np.floor(since / HOUR).astype(np.int64)
    count = 24 * len(orbit.states)
    first = 60 * np.random.default_rng(orbit.seed).integers(0, LAST_MINUTE + 1, size=count)
    into = since - hours * HOUR - first[hours]
    is_near = np.zeros(len(moments), dtype=np.bool_)
    for push in orbit.pushes:
        is_near |= (moments > float(push.starts_at) - AROUND) & (
            moments < float(push.ends_at) + AROUND
        )
    return (into >= 0) & (into < WITHHELD) & ~is_near


def usable_rows(forecasts: list[Forecast], age: Seconds) -> list[NDArray[np.bool_]]:
    """Find the rows of each forecast that no newer one replaces, and no reboost has overtaken.

    Args:
        forecasts: In the order of their first moments.
        age: How old a row may be, counted from the first one of its file.

    Returns:
        For each forecast, whether each row is usable.
    """
    starts = [float(forecast.flight.moments[0]) for forecast in forecasts]
    events = [*starts, *(float(reboost.starts_at) for reboost in REBOOSTS)]
    return [
        (forecast.flight.moments <= start + float(age))
        & (forecast.flight.moments < min((at for at in events if at > start), default=np.inf))
        for start, forecast in zip(starts, forecasts, strict=True)
    ]


def _every_16_minutes(moments: NDArray[np.float64]) -> NDArray[np.bool_]:
    """Pick the row nearest to each 16th minute. Rows are not evenly spaced."""
    wanted = np.arange(moments[0], moments[-1], FORECAST_EVERY)
    nearest = np.abs(np.subtract.outer(wanted, moments)).argmin(axis=1)
    is_picked = np.zeros(len(moments), dtype=np.bool_)
    is_picked[nearest[np.abs(moments[nearest] - wanted) <= NEAR]] = True
    return is_picked


def choose_evidence(first: RecordedOrbit, forecasts: list[Forecast], measured: Samples) -> Evidence:
    """Pick the positions for the fit, and say how far each may be off.

    A fresh position of NASA counts more than one of MAXI, and less with every hour of its age.

    Args:
        first: The first guess, with its seed and pushes.
        forecasts: In the order of their first moments.
        measured: What MAXI recorded, about once a minute.

    Returns:
        The positions within the days of the orbit, in the order of their times.
    """
    moments: list[NDArray[np.float64]] = []
    points: list[NDArray[np.float64]] = []
    scatter: list[NDArray[np.float64]] = []
    for forecast, usable in zip(
        forecasts, usable_rows(forecasts, Seconds(USED_SECONDS)), strict=True
    ):
        flight = forecast.flight
        is_used = usable & _every_16_minutes(flight.moments)
        age = (flight.moments[is_used] - flight.moments[0]) / DAY
        moments.append(flight.moments[is_used])
        points.append(flight.states[is_used, :3])
        scatter.append(np.column_stack([30 + 30 * age, 60 + 250 * age**2, 60 + 10 * age]))
    begin, end = float(first.starts_at), float(first.starts_at) + DAY * len(first.states)
    is_inside = (measured.moments >= begin) & (measured.moments < end)
    inside = np.nonzero(is_inside)[0]
    seen = inside[~is_withheld(first, measured.moments[inside])]
    _, picked = np.unique(measured.moments[seen] // MEASURED_EVERY, return_index=True)
    moments.append(measured.moments[seen[picked]])
    points.append(measured.states[seen[picked], :3])
    scatter.append(np.tile(MEASURED_SCATTER, (len(picked), 1)))
    every = np.concatenate(moments)
    is_measured = np.arange(len(every)) >= len(every) - len(picked)
    order = np.argsort(every, kind="stable")
    order = order[(every[order] >= begin) & (every[order] < end)]
    burns = {push.starts_at for push in REBOOSTS}
    doubts = [
        np.multiply(
            REBOOST_DOUBT if push.starts_at in burns else TURN_DOUBT,
            float(push.ends_at - push.starts_at),
        )
        for push in first.pushes
    ]
    return Evidence(
        moments=every[order],
        points=np.concatenate(points)[order],
        scatter=np.concatenate(scatter)[order],
        is_measured=is_measured[order],
        gain_doubt=np.reshape(doubts, (-1, 3)),
        drag_doubt=np.inf,
        sunlight_doubt=np.inf,
    )
