"""From the downloaded files to the records that the simulator replays (SIM-007 to SIM-009)."""

import gzip
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
import satkit
from numpy.typing import NDArray

from pact.bench.replay.evidence import REBOOSTS, choose_evidence
from pact.bench.replay.fit import Evidence, Fit, fit_orbit
from pact.bench.replay.maxi import read_positions, read_turns
from pact.bench.replay.nasa import Forecast, newest_of_each, read_forecast
from pact.bench.replay.samples import RunAll, Samples, between_samples
from pact.bench.replay.turning import LONGEST_STEP, relative_turns, thin_out, turn_moments
from pact.bench.world.flight_records import Push, RecordedAttitude, RecordedOrbit
from pact.bench.world.propagation import DAY, day_states, flight_settings
from pact.common.contracts.units import MetersPerSecond, Seconds

FIRST_DRAG = 0.006
FIRST_SUNLIGHT = 0.005
HALF_PUSH = 300.0
COARSE = 60
FINE_STEP = 10.0
AROUND_REBOOST = 3 * 3600.0
LONGEST_FLIGHT = 3600.0
NEAR_REBOOST_SCATTER = (20.0, 40.0, 20.0)
NEAR_REBOOST_DRAG_DOUBT = 0.003
NEAR_REBOOST_SUNLIGHT_DOUBT = 1e-6


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Sources:
    """What was measured or expected at the time.

    Attributes:
        forecasts: NASA's files, in the order of their first moments.
        measured: MAXI's positions, about one a minute.
        turn_files: MAXI's attitude, one file for each day, in order.
    """

    forecasts: list[Forecast]
    measured: Samples
    turn_files: list[Path]


def _read_day(path: Path) -> Samples:
    """Read one of MAXI's files of positions."""
    return read_positions(gzip.decompress(path.read_bytes()))


def _read_forecast(path: Path) -> Forecast:
    """Read one of NASA's files."""
    return read_forecast(path.read_text(encoding="utf-8"))


def read_sources(folder: Path, run_all: RunAll) -> Sources:
    """Read the files that `pact-replay fetch` has stored.

    Args:
        folder: Where they are.
        run_all: Applies a function to every task, in order; for example side by side.

    Returns:
        Their contents.

    Raises:
        ValueError: If a file is damaged.
        FileNotFoundError: If there are no files.
    """
    paths = [sorted(folder.glob(p)) for p in ("nasa/*.txt", "maxi/*.orb.gz", "maxi/*.iat.gz")]
    if not all(paths):
        raise FileNotFoundError(f"{folder} does not hold the files of NASA and MAXI")
    days = list(run_all(_read_day, paths[1]))
    moments, chosen = np.unique(np.concatenate([day.moments for day in days]), return_index=True)
    return Sources(
        forecasts=newest_of_each(list(run_all(_read_forecast, paths[0]))),
        measured=Samples(moments=moments, states=np.vstack([d.states for d in days])[chosen]),
        turn_files=paths[2],
    )


def _coarse_turns(task: tuple[Path, Samples]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Read one day of attitude, about once a minute, against MAXI's own orbit."""
    path, measured = task
    moments, turns = read_turns(gzip.decompress(path.read_bytes()))
    moments, turns = moments[::COARSE], turns[::COARSE]
    return moments, relative_turns(turns, between_samples(measured, moments))


def _state_at(measured: Samples, moment: Seconds) -> NDArray[np.float64]:
    """Fly from the nearest position of MAXI to a moment, which takes long if that is far off."""
    away = np.abs(measured.moments - float(moment))
    nearest = away.argmin()
    if away[nearest] > LONGEST_FLIGHT:
        raise ValueError(f"MAXI recorded no position within an hour of {float(moment):.0f}")
    return satkit.propagate(
        measured.states[nearest],
        satkit.time.from_unixtime(float(measured.moments[nearest])),
        satkit.time.from_unixtime(float(moment)),
        propsettings=flight_settings(),
        satproperties=satkit.satproperties(cdaoverm=FIRST_DRAG, craoverm=FIRST_SUNLIGHT),
    ).state_end


def _first_guess(sources: Sources, seed: int, run_all: RunAll) -> RecordedOrbit:
    """Prepare the fit: find the turns, and take the midnights from MAXI's orbit.

    Args:
        sources: All files.
        seed: Chooses the positions that are withheld.
        run_all: Applies a function to every task, in order; for example side by side.

    Returns:
        An orbit that is off by some kilometers at the end of each day.

    Raises:
        ValueError: If MAXI recorded nothing within an hour of a midnight.
    """
    seen = list(run_all(_coarse_turns, [(path, sources.measured) for path in sources.turn_files]))
    middles = turn_moments(
        np.concatenate([moments for moments, _ in seen]), np.vstack([turns for _, turns in seen])
    )
    pushes = [
        Push(
            starts_at=Seconds(float(middle) - HALF_PUSH),
            ends_at=Seconds(float(middle) + HALF_PUSH),
            radial=MetersPerSecond(0),
            along=MetersPerSecond(0),
            across=MetersPerSecond(0),
        )
        for middle in middles
    ]
    begin, end = (round(float(at) / DAY) for at in sources.measured.moments[[0, -1]])
    midnights = [Seconds(midnight) for midnight in (DAY * np.arange(begin, end)).tolist()]
    reboosts = [r for r in REBOOSTS if begin * DAY <= float(r.starts_at) < end * DAY]
    return RecordedOrbit(
        seed=seed,
        sunlight=FIRST_SUNLIGHT,
        starts_at=midnights[0],
        states=np.array([_state_at(sources.measured, midnight) for midnight in midnights]),
        drag=np.full((len(midnights), 4), FIRST_DRAG),
        pushes=tuple(sorted([*reboosts, *pushes], key=lambda push: push.starts_at)),
    )


def fit_period(sources: Sources, seed: int, run_all: RunAll) -> Fit:
    """Fit the orbit of the whole period.

    Args:
        sources: All files.
        seed: Chooses the positions that are withheld.
        run_all: Applies a function to every task, in order; for example side by side.

    Returns:
        The orbit, which starts one day before the period of the simulator.

    Raises:
        ValueError: If MAXI recorded nothing within an hour of a midnight, or no orbit fits.
    """
    first = _first_guess(sources, seed, run_all)
    evidence = choose_evidence(first, sources.forecasts, sources.measured)
    return fit_orbit(first, evidence, run_all)


def fit_reboost(orbit: RecordedOrbit, measured: Samples, reboost: Push) -> Push:
    """Measure one reboost by itself, from all positions of MAXI within three hours of it.

    Args:
        orbit: The finished one gives the first guess, but not the strength of the reboost.
        measured: What MAXI recorded.
        reboost: Its times, and what is believed of its strength.

    Returns:
        The same reboost with the measured gains.
    """
    begin = float(reboost.starts_at) - AROUND_REBOOST
    end = float(reboost.ends_at) + AROUND_REBOOST
    first, last = (int((at - float(orbit.starts_at)) // DAY) for at in (begin, end))
    days = slice(first, last + 1)
    is_near = (measured.moments >= begin) & (measured.moments <= end)
    starts_at = float(orbit.starts_at) + first * DAY
    part = RecordedOrbit(
        seed=orbit.seed,
        sunlight=orbit.sunlight,
        starts_at=Seconds(starts_at),
        states=orbit.states[days],
        drag=orbit.drag[days],
        pushes=(reboost,),
    )
    guess = choose_evidence(part, [], measured)
    evidence = Evidence(
        moments=measured.moments[is_near],
        points=measured.states[is_near, :3],
        scatter=np.tile(NEAR_REBOOST_SCATTER, (int(is_near.sum()), 1)),
        is_measured=np.ones(int(is_near.sum()), dtype=np.bool_),
        gain_doubt=guess.gain_doubt,
        drag_doubt=NEAR_REBOOST_DRAG_DOUBT,
        sunlight_doubt=NEAR_REBOOST_SUNLIGHT_DOUBT,
    )
    (found,) = fit_orbit(part, evidence).orbit.pushes
    return found


def _thin_day(task: tuple[Path, RecordedOrbit]) -> RecordedAttitude:
    """Turn one day of attitude into few points, against the fitted orbit."""
    path, orbit = task
    moments, turns = read_turns(gzip.decompress(path.read_bytes()))
    day = int((moments[len(moments) // 2] - float(orbit.starts_at)) // DAY)
    begin = float(orbit.starts_at) + day * DAY
    grid = np.arange(0, DAY, FINE_STEP)
    flown = np.vstack(
        [day_states(orbit, d, begin + (d - day) * DAY + grid) for d in (day, day + 1)]
    )
    samples = Samples(moments=begin + np.concatenate([grid, DAY + grid]), states=flown)
    is_inside = (moments >= begin) & (moments <= samples.moments[-1])
    moments, turns = moments[is_inside], turns[is_inside]
    return thin_out(moments, relative_turns(turns, between_samples(samples, moments)))


def thin_period(sources: Sources, orbit: RecordedOrbit, run_all: RunAll) -> RecordedAttitude:
    """Turn all of MAXI's attitude into few points, against the fitted orbit.

    The last row of most files is also the first one of the next. It counts once.

    Args:
        sources: All files.
        orbit: The fitted one.
        run_all: Applies a function to every task, in order; for example side by side.

    Returns:
        The points of all days.
    """
    days = list(run_all(_thin_day, [(path, orbit) for path in sources.turn_files]))
    is_kept = [np.ones(len(day.moments), dtype=np.bool_) for day in days]
    for (day, following), is_before in zip(pairwise(days), is_kept, strict=False):
        day.is_unseen[-1] = following.moments[0] - day.moments[-1] > LONGEST_STEP
        is_before[:] = day.moments < following.moments[0]
    is_mine = np.concatenate(is_kept)
    return RecordedAttitude(
        moments=np.concatenate([day.moments for day in days])[is_mine],
        turns=np.vstack([day.turns for day in days])[is_mine],
        is_unseen=np.concatenate([day.is_unseen for day in days])[is_mine],
    )
