"""The command `pact-replay`, which makes the records of the station's real flight.

It is run by hand, and only if the records have to change. To simulate, nobody needs it.
"""

import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from pact.bench.replay.download import fetch
from pact.bench.replay.judge import Judgment, fresh_positions, judge, withheld_positions
from pact.bench.replay.prepare import fit_period, read_sources, thin_period
from pact.bench.replay.samples import RunAll, Samples
from pact.bench.world.flight_records import (
    ElementSet,
    read_attitude,
    write_attitude,
    write_element_sets,
    write_orbit,
)
from pact.common.contracts.orbit import read_orbit_data
from pact.common.contracts.units import Seconds

RECORDS = Path("packages/bench/src/pact/bench/world/records")
POSITIONS = Path("packages/bench/tests/positions.csv")
HISTORY = "space_track/gp_history_25544.json"
FIRST_DAY, LAST_DAY = 61010, 61284
FIRST_DATE, LAST_DATE = "2025-12-01", "2026-09-01"
EVERY = {"maxi": 20, "nasa": 15}


def read_history(text: str) -> tuple[ElementSet, ...]:
    """Read the element sets of the station from Space-Track.

    Args:
        text: What its class `gp_history` gives as JSON.

    Returns:
        Each set once, in the order in which they came out.

    Raises:
        ValueError: If a set is damaged or about another satellite.
    """
    found = {
        int(row["GP_ID"]): ElementSet(
            created_at=Seconds(
                dt.datetime.fromisoformat(row["CREATION_DATE"]).replace(tzinfo=dt.UTC).timestamp()
            ),
            number=int(row["GP_ID"]),
            orbit=read_orbit_data(f"{row['TLE_LINE1']}\n{row['TLE_LINE2']}"),
        )
        for row in json.loads(text)
    }
    return tuple(sorted(found.values(), key=lambda one: (one.created_at, one.number)))


def _cut_earth_orientation(text: str) -> str:
    """Keep the days of the period, with a margin."""
    kept = [line for line in text.splitlines() if FIRST_DAY <= float(line[7:15]) <= LAST_DAY]
    return "\n".join([*kept, ""])


def _cut_space_weather(text: str) -> str:
    """Keep the head, and the days of the period with a margin."""
    head, *lines = text.splitlines()
    kept = [line for line in lines if FIRST_DATE <= line[:10] <= LAST_DATE]
    return "\n".join([head, *kept, ""])


def _some_positions(name: str, samples: Samples) -> str:
    """Write down a few positions, against which the tests compare the orbit."""
    every = EVERY[name]
    return "".join(
        f"{name},{moment:.3f},{x:.1f},{y:.1f},{z:.1f}\n"
        for moment, (x, y, z) in zip(
            samples.moments[::every].tolist(), samples.states[::every, :3].tolist(), strict=True
        )
    )


def _cut(raw: Path) -> None:
    """Make the records of nature, which satkit reads when a process starts."""
    cuts = {
        "earth_orientation.txt": _cut_earth_orientation,
        "space_weather.csv": _cut_space_weather,
    }
    for name, cut in cuts.items():
        (RECORDS / name).write_bytes(cut((raw / name).read_bytes().decode()).encode())


def _make(raw: Path, seed: int, run_all: RunAll) -> Judgment:
    """Make every record from the files that were fetched, and judge them."""
    _cut(raw)
    sets = read_history((raw / HISTORY).read_bytes().decode())
    sources = read_sources(raw, run_all)
    fit = fit_period(sources, seed, run_all)
    attitude = write_attitude(thin_period(sources, fit.orbit, run_all))
    withheld = withheld_positions(fit.orbit, sources.measured)
    fresh = fresh_positions(sources.forecasts)
    made = {
        RECORDS / "orbit.csv": write_orbit(fit.orbit),
        RECORDS / "attitude.csv": attitude,
        RECORDS / "elements.csv": write_element_sets(sets),
        POSITIONS: _some_positions("maxi", withheld) + _some_positions("nasa", fresh),
    }
    for path, text in made.items():
        path.write_bytes(text.encode())
    return judge(sources, fit, read_attitude(attitude), sets, run_all)


def main() -> None:
    """Run `pact-replay`.

    Raises:
        SystemExit: If a file is missing or damaged, or the orbit misses a limit.
    """
    parser = argparse.ArgumentParser(prog="pact-replay", description="Make the flight records.")
    parser.add_argument("raw", type=Path, help="the folder of the downloaded files, 1.9 GB")
    parser.add_argument("--fetch", action="store_true", help="first download what is missing")
    parser.add_argument("--seed", type=int, required=True, help="chooses what judges the fit")
    parser.add_argument("--jobs", type=int, default=2, help="how many days to fly side by side")
    given = parser.parse_args()
    try:
        if given.fetch:
            fetch(given.raw)
        with ProcessPoolExecutor(given.jobs) as pool:
            judgment = _make(given.raw, given.seed, pool.map)
    except (OSError, ValueError) as error:
        raise SystemExit(f"no records: {error}") from error
    sys.stdout.write(judgment.report)
    if not judgment.is_good:
        raise SystemExit("the orbit misses a limit")
