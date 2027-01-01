"""Computing the station's flight between the recorded midnights, with satkit (SIM-007).

The fit, the simulator and the tests all call `day_states`. satkit chooses its own steps, so a
second way to call it would give a slightly different orbit.
"""

from functools import cache, lru_cache
from importlib import resources
from itertools import pairwise
from pathlib import Path

import numpy as np
import satkit
import satkit_data
from numpy.typing import NDArray

from pact.bench.world.flight_records import RecordedOrbit

DAY = 86400.0
DRAG_PIECE = 21600.0


@cache
def flight_settings() -> satkit.propsettings:
    """Give satkit our records of space weather and the Earth's turning, and forbid downloads.

    Returns:
        How exactly satkit has to compute, and which forces of nature count.
    """
    records = resources.files("pact.bench.world") / "records"
    satkit.utils.set_offline(enabled=True)
    satkit.utils.set_datadir(Path(satkit_data.__file__).parent / "data")
    satkit.eop.init_from_bytes((records / "earth_orientation.txt").read_bytes())
    satkit.spaceweather.init_from_bytes((records / "space_weather.csv").read_bytes())
    return satkit.propsettings(abs_error=1e-5, rel_error=1e-11, gravity_degree=36)


@lru_cache(maxsize=4)
def _pieces(orbit: RecordedOrbit, day: int) -> tuple[NDArray[np.float64], list[satkit.propresult]]:
    """Fly one day, with a new piece wherever the drag or a push changes.

    In one piece, the integrator can step over the edge of a push without noticing.
    """
    settings = flight_settings()
    begin = float(orbit.starts_at) + day * DAY
    changes = {float(at) for push in orbit.pushes for at in (push.starts_at, push.ends_at)}
    changes |= {begin + quarter * DRAG_PIECE for quarter in range(5)}
    edges = sorted(at for at in changes if begin <= at <= begin + DAY)
    flown: list[satkit.propresult] = []
    state = orbit.states[day]
    for first, last in pairwise(edges):
        thrusts = [
            satkit.thrust.constant(
                np.array([float(push.radial), float(push.along), float(push.across)])
                / float(push.ends_at - push.starts_at),
                satkit.time.from_unixtime(first),
                satkit.time.from_unixtime(last),
                frame=satkit.frame.RTN,
            )
            for push in orbit.pushes
            if float(push.starts_at) <= first < float(push.ends_at)
        ]
        body = satkit.satproperties(
            cdaoverm=float(orbit.drag[day, int((first - begin) // DRAG_PIECE)]),
            craoverm=orbit.sunlight,
            thrusts=thrusts,
        )
        flown.append(
            satkit.propagate(
                state,
                satkit.time.from_unixtime(first),
                satkit.time.from_unixtime(last),
                propsettings=settings,
                satproperties=body,
            )
        )
        state = flown[-1].state_end
    return np.array(edges[:-1]), flown


def day_states(orbit: RecordedOrbit, day: int, moments: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute where the station is at any moments of one day.

    Args:
        orbit: The recorded one, or a trial of the fit.
        day: Counted from 0.
        moments: Seconds since 1970 in UTC, from the midnight before the day to the one after it.

    Returns:
        One row for each moment: x, y, z in m and their speeds in m/s, on GCRF axes.

    Raises:
        ValueError: If the day is not recorded, or a moment lies outside it.
    """
    if not 0 <= day < len(orbit.states):
        raise ValueError(f"day {day} is not one of the {len(orbit.states)} that are recorded")
    begin = float(orbit.starts_at) + day * DAY
    if not ((begin <= moments) & (moments <= begin + DAY)).all():
        raise ValueError(f"not all moments lie in day {day}, which begins at {begin:.0f}")
    edges, flown = _pieces(orbit, day)
    pieces = np.searchsorted(edges, moments, side="right") - 1
    states = np.zeros((len(moments), 6))
    for piece, result in enumerate(flown):
        chosen = pieces == piece
        states[chosen] = result.interp(
            [satkit.time.from_unixtime(at) for at in moments[chosen].tolist()]
        )
    return states
