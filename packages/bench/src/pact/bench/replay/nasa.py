"""What NASA expected of the station's flight, several times a week, in its public OEM files."""

import datetime as dt
from dataclasses import dataclass

import numpy as np
import satkit

from pact.bench.replay.maxi import frame_bias
from pact.bench.replay.samples import Samples
from pact.bench.world.propagation import flight_settings

DAMAGED_FILE = "2026-06-10T16:58:36.675"
DAMAGED_ROWS = 10
LARGEST_JUMP = 20.0
USED_SECONDS = 1.5 * 86400


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Forecast:
    """One file. It covers 15 days, and is less exact with each of them.

    Attributes:
        made_at: When NASA wrote it, as text that sorts by time.
        flight: The expected states, a few minutes apart, with some runs of 2 seconds.
    """

    made_at: str
    flight: Samples


def _check_steps(flight: Samples) -> None:
    """Fly from row to row, as far as the rows are used, and refuse a jump."""
    is_used = flight.moments - flight.moments[0] <= USED_SECONDS
    moments = [satkit.time.from_unixtime(at) for at in flight.moments[is_used].tolist()]
    states, settings = flight.states[is_used], flight_settings()
    for first, last, state, expected in zip(moments, moments[1:], states, states[1:], strict=False):
        reached = satkit.propagate(state, first, last, propsettings=settings).pos
        if np.linalg.norm(reached - expected[:3]) > LARGEST_JUMP:
            raise ValueError(f"NASA's positions jump at {last}")


def read_forecast(text: str) -> Forecast:
    """Read one of NASA's files.

    The first ten rows of the file of 10 June 2026 fit each other, but lie 76 km from the rest. They
    are left out.

    Args:
        text: The file, in the format OEM of CCSDS.

    Returns:
        Its states on GCRF axes.

    Raises:
        ValueError: If it is not about the station, not on J2000 axes in UTC, or jumps by more than
            20 m between two rows of the first 1.5 days.
    """
    lines = text.splitlines()
    heads = dict(line.split(" = ", 1) for line in lines if " = " in line)
    head = {name.strip(): value.strip() for name, value in heads.items()}
    wanted = {"OBJECT_ID": "1998-067-A", "REF_FRAME": "EME2000", "TIME_SYSTEM": "UTC"}
    if any((name, value) not in head.items() for name, value in wanted.items()):
        raise ValueError("this is not a file of NASA about the station")
    rows = [line.split() for line in lines if line[:2] == "20"]
    rows = rows[DAMAGED_ROWS if head["CREATION_DATE"] == DAMAGED_FILE else 0 :]
    times = [dt.datetime.fromisoformat(row[0]).replace(tzinfo=dt.UTC) for row in rows]
    states = 1000 * np.array([row[1:7] for row in rows], dtype=np.float64)
    bias = frame_bias()
    flight = Samples(
        moments=np.array([time.timestamp() for time in times]),
        states=np.hstack([states[:, :3] @ bias, states[:, 3:] @ bias]),
    )
    _check_steps(flight)
    return Forecast(made_at=head["CREATION_DATE"], flight=flight)


def newest_of_each(forecasts: list[Forecast]) -> list[Forecast]:
    """Put files in order, and keep only the last one of those that begin at the same time.

    Args:
        forecasts: In any order.

    Returns:
        In the order of their first moments.
    """
    ordered = sorted(forecasts, key=lambda file: file.made_at)
    newest = {float(file.flight.moments[0]): file for file in ordered}
    return [newest[start] for start in sorted(newest)]
