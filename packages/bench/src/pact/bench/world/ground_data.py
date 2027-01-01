"""What the ground knew about the station at the time: published orbit data and a plan (SIM-008)."""

import numpy as np

from pact.bench.world.attitude import needed_points, recorded_turns
from pact.bench.world.flight_records import RecordedAttitude
from pact.bench.world.orbit import TrueOrbit, replayed_period
from pact.common.contracts.orbit import Attitude, AttitudePlan, OrbitData, PlannedAttitude
from pact.common.contracts.units import Degrees, Seconds

TOLERANCE = Degrees(0.25)


def published_orbit_data(orbit: TrueOrbit, moment: Seconds) -> OrbitData:
    """Pick the newest orbit data that had come out by a moment.

    Args:
        orbit: The replayed one, with every published element set.
        moment: In true UTC, from 15 January 2026 on. So a mission can begin with older data.

    Returns:
        The set with the newest epoch. Of two for the same epoch, the one that came out later.

    Raises:
        ValueError: If nothing had come out yet.
    """
    known = [one for one in orbit.element_sets if one.created_at <= moment]
    if not known:
        raise ValueError(f"no orbit data had come out by {moment:.0f}")
    newest = max(known, key=lambda one: (one.orbit.epoch_at, one.created_at, one.number))
    return newest.orbit


def planned_attitudes(orbit: TrueOrbit, moment: Seconds, until: Seconds) -> AttitudePlan:
    """Plan how the station will be turned. The plan is the truth, within 0.25 degrees (SIM-014).

    Args:
        orbit: The replayed one.
        moment: When the plan is made, in true UTC. It may lie before the replayed period.
        until: Up to when it reaches.

    Returns:
        A plan that begins with the present attitude, or with the replayed period if that is later,
        and ends with that period at the latest.

    Raises:
        ValueError: If the plan would hold nothing of the replayed period.
    """
    first, last = replayed_period(orbit)
    begin, end = max(float(moment), float(first)), min(float(until), float(last))
    if not begin <= end:
        raise ValueError(f"nothing is replayed from {moment:.0f} to {until:.0f}")
    record = orbit.attitude
    is_inside = (record.moments > begin) & (record.moments < end)
    moments = np.unique(np.concatenate([[begin], record.moments[is_inside], [end]]))
    part = RecordedAttitude(
        moments=moments,
        turns=recorded_turns(record, moments),
        is_unseen=np.zeros(len(moments), dtype=np.bool_),
    )
    is_needed = needed_points(part, part.is_unseen, TOLERANCE)
    rows = zip(moments[is_needed].tolist(), part.turns[is_needed].tolist(), strict=True)
    return AttitudePlan(
        made_at=moment,
        points=tuple(
            PlannedAttitude(valid_at=Seconds(at), attitude=Attitude(w=w, x=x, y=y, z=z))
            for at, (w, x, y, z) in rows
        ),
    )
