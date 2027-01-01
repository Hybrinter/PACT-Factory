"""Measuring how well the finished records agree with what was measured (SIM-013)."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import satkit
from numpy.typing import NDArray

from pact.bench.replay.evidence import REBOOSTS, is_withheld, usable_rows
from pact.bench.replay.fit import Fit
from pact.bench.replay.nasa import Forecast
from pact.bench.replay.prepare import Sources, fit_reboost
from pact.bench.replay.samples import RunAll, Samples, misses
from pact.bench.world.flight_records import (
    ElementSet,
    Push,
    RecordedAttitude,
    RecordedOrbit,
)
from pact.bench.world.propagation import DAY, day_states
from pact.common.contracts.units import Meters, Seconds

PERIOD = (1769904000.0, 1785542400.0)
MOST_OFF = 500.0
SHARE = 0.95
FRESH = 6 * 3600.0
MOST_GAIN_ERROR = 0.03
AGES = (0, 1, 3, 7, 14, 21)
LONG_GAP = 60.0


@dataclass(frozen=True, slots=True, kw_only=True)
class Judgment:
    """What the preparation found.

    Attributes:
        report: A page in Markdown, with every number.
        is_good: Whether all limits are met.
    """

    report: str
    is_good: bool


def _day_misses(
    task: tuple[RecordedOrbit, int, NDArray[np.float64], NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Measure how far the points of one day lie from the orbit."""
    orbit, day, moments, points = task
    return misses(day_states(orbit, day, moments), points)


def distances(orbit: RecordedOrbit, samples: Samples, run_all: RunAll) -> NDArray[np.float64]:
    """Measure how far positions lie from the orbit.

    Args:
        orbit: The finished one.
        samples: Positions within its days.
        run_all: Applies a function to every task, in order; for example side by side.

    Returns:
        For each position, the distance in m: upwards, along the orbit, and across it.
    """
    days = np.floor((samples.moments - float(orbit.starts_at)) / DAY).astype(np.int64)
    parts = [np.nonzero(days == day)[0] for day in np.unique(days)]
    tasks = [
        (orbit, int(days[part[0]]), samples.moments[part], samples.states[part]) for part in parts
    ]
    found = np.zeros((len(days), 3))
    for part, off in zip(parts, run_all(_day_misses, tasks), strict=True):
        found[part] = off
    return found


def _chosen(samples: Samples, is_chosen: NDArray[np.bool_]) -> Samples:
    """Keep some of the samples."""
    return Samples(moments=samples.moments[is_chosen], states=samples.states[is_chosen])


def withheld_positions(orbit: RecordedOrbit, measured: Samples) -> Samples:
    """Give the positions of MAXI in the period that the fit never saw.

    Args:
        orbit: Its seed decides.
        measured: All positions of MAXI.

    Returns:
        About ten in every hour.
    """
    inside = _chosen(measured, (measured.moments >= PERIOD[0]) & (measured.moments < PERIOD[1]))
    return _chosen(inside, is_withheld(orbit, inside.moments))


def fresh_positions(forecasts: list[Forecast]) -> Samples:
    """Give NASA's positions of the first six hours of each file, within the period.

    Args:
        forecasts: In the order of their first moments.

    Returns:
        Every such row.
    """
    flights = [
        _chosen(forecast.flight, is_usable)
        for forecast, is_usable in zip(
            forecasts, usable_rows(forecasts, Seconds(FRESH)), strict=True
        )
    ]
    every = Samples(
        moments=np.concatenate([flight.moments for flight in flights]),
        states=np.vstack([flight.states for flight in flights]),
    )
    return _chosen(every, (every.moments >= PERIOD[0]) & (every.moments < PERIOD[1]))


def _summary(name: str, off: NDArray[np.float64]) -> str:
    """Write one line of the table of distances."""
    length = np.linalg.norm(off, axis=1)
    return (
        f"| {name} | {len(length)} | {np.median(length):.0f} | {np.percentile(length, 95):.0f} "
        f"| {length.max():.0f} | {100 * np.mean(length <= MOST_OFF):.2f}% |"
    )


def _day_name(moment: Seconds) -> str:
    """Write a moment as a date and a time."""
    return str(np.datetime64(int(float(moment)), "s")).replace("T", " ")


def _gains(push: Push) -> NDArray[np.float64]:
    """List the three gains of a push."""
    return np.array([float(push.radial), float(push.along), float(push.across)])


def _age_task(task: tuple[RecordedOrbit, ElementSet, int]) -> Meters:
    """Measure how far an element set is off after some days, in m."""
    orbit, elements, age = task
    moment = float(elements.orbit.epoch_at) + age * DAY
    at = satkit.time.from_unixtime(moment)
    tle = satkit.TLE.from_lines([elements.orbit.first_line, elements.orbit.second_line])
    place = np.ravel(satkit.sgp4(tle, at)[0])
    turn = satkit.frametransform.rotation(satkit.frame.TEME, satkit.frame.GCRF, at)
    day = int((moment - float(orbit.starts_at)) // DAY)
    off = misses(day_states(orbit, day, np.array([moment])), np.array([turn * place]))
    return Meters(float(np.linalg.norm(off)))


def _age_lines(orbit: RecordedOrbit, sets: tuple[ElementSet, ...], run_all: RunAll) -> list[str]:
    """Write how far the published element sets are off, by their age. No limit applies."""
    lines: list[str] = []
    begin = float(orbit.starts_at)
    for age in AGES:
        tasks = [
            (orbit, elements, age)
            for elements in sets
            if 0 <= float(elements.orbit.epoch_at) + age * DAY - begin < len(orbit.states) * DAY
        ]
        if not tasks:
            continue
        off = np.array(list(run_all(_age_task, tasks))) / 1000
        lines.append(
            f"| {age} | {len(off)} | {np.median(off):.2f} | {np.percentile(off, 95):.2f} "
            f"| {off.max():.2f} |"
        )
    return lines


def _measure_alone(task: tuple[RecordedOrbit, Samples, Push]) -> Push:
    """Measure one reboost from MAXI's positions around it."""
    return fit_reboost(*task)


def judge(
    sources: Sources,
    fit: Fit,
    attitude: RecordedAttitude,
    sets: tuple[ElementSet, ...],
    run_all: RunAll,
) -> Judgment:
    """Compare the finished records with everything that was measured, and write it down.

    Args:
        sources: All files.
        fit: The finished orbit.
        attitude: The finished attitude.
        sets: The published element sets, which the fit never saw.
        run_all: Applies a function to every task, in order; for example side by side.

    Returns:
        The report, and whether the limits of SIM-013 and of the design are met.
    """
    orbit = fit.orbit
    withheld = withheld_positions(orbit, sources.measured)
    off = distances(orbit, withheld, run_all)
    is_near = np.zeros(len(off), dtype=np.bool_)
    for reboost in REBOOSTS:
        is_near |= np.abs(withheld.moments - float(reboost.starts_at)) < DAY
    fresh = distances(orbit, fresh_positions(sources.forecasts), run_all)
    burns = {push.starts_at: push for push in orbit.pushes}
    guesses = [reboost for reboost in REBOOSTS if reboost.starts_at in burns]
    alone = run_all(_measure_alone, [(orbit, sources.measured, guess) for guess in guesses])
    pairs = [(burns[own.starts_at], own) for own in alone]
    gain_error = max((abs(float(a.along - b.along)) for a, b in pairs), default=0)
    checks = {
        "95% of MAXI's withheld positions within 500 m": np.percentile(
            np.linalg.norm(off, axis=1), 100 * SHARE
        )
        <= MOST_OFF,
        "95% of NASA's fresh positions within 500 m": np.percentile(
            np.linalg.norm(fresh, axis=1), 100 * SHARE
        )
        <= MOST_OFF,
        "each reboost within 0.03 m/s of its own fit": gain_error <= MOST_GAIN_ERROR,
    }
    dropped = Counter(
        (_day_name(moment)[:10], "MAXI" if is_measured else "NASA")
        for moment, is_measured in zip(
            fit.evidence.moments[fit.is_dropped],
            fit.evidence.is_measured[fit.is_dropped],
            strict=True,
        )
    )
    gaps = np.diff(attitude.moments)
    is_gap = attitude.is_unseen[:-1] & (gaps > LONG_GAP)
    lines = [
        "# How well the replayed flight agrees with what was measured",
        "",
        *(f"- {'met' if is_met else '**MISSED**'}: {name}" for name, is_met in checks.items()),
        f"- Largest join at midnight: {float(fit.largest_join):.3f} m",
        f"- Largest join of the speed: {1000 * float(fit.largest_speed_join):.3f} mm/s",
        f"- Seed: {orbit.seed}",
        f"- Sunlight factor: {orbit.sunlight:.5f} m2/kg",
        f"- Drag factors: {orbit.drag.min():.5f} to {orbit.drag.max():.5f} m2/kg",
        "",
        "| Positions | Number | Median, m | 95% within, m | Largest, m | Within 500 m |",
        "| --- | --- | --- | --- | --- | --- |",
        _summary("MAXI, withheld from the fit", off),
        _summary("the same within a day of a reboost", off[is_near]),
        _summary("NASA, first six hours of each file", fresh),
        "",
        "| Reboost | Gain in the orbit: radial, along, across, m/s | Fitted alone |",
        "| --- | --- | --- |",
        *(
            f"| {_day_name(burn.starts_at)} "
            + "".join(f"| {', '.join(f'{gain:.3f}' for gain in _gains(p))} " for p in (burn, own))
            + "|"
            for burn, own in pairs
        ),
        "",
        "| Age of an element set, days | Number | Median, km | 95% within, km | Largest, km |",
        "| --- | --- | --- | --- | --- |",
        *_age_lines(orbit, sets, run_all),
        "",
        f"Dropped, as more than 5 sigma off: {fit.is_dropped.sum()} of {len(fit.is_dropped)}.",
        "",
        *(f"- {day}: {count} of {source}" for (day, source), count in sorted(dropped.items())),
        "",
        f"The attitude has {len(attitude.moments)} points and {is_gap.sum()} gaps over a minute.",
        "A turn there and back would not show in them:",
        "",
        *(
            f"- {_day_name(moment)}: {gap / 60:.0f} min"
            for moment, gap in zip(attitude.moments[:-1][is_gap], gaps[is_gap], strict=True)
        ),
    ]
    return Judgment(report="\n".join(lines) + "\n", is_good=all(checks.values()))
