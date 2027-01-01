"""What the simulated ground sends up about the station, when, and what goes wrong (SIM-014).

Every weekday at 15:00 UTC, it picks the newest orbit data and makes a plan of the attitude. From
then on, neither changes. If it is sent late, it is sent as it was.
"""

import datetime as dt
import math
from dataclasses import dataclass, replace
from itertools import pairwise

from pact.bench.world.attitude import turned_by
from pact.bench.world.ground_data import planned_attitudes, published_orbit_data
from pact.bench.world.link import LinkEnd
from pact.bench.world.orbit import TrueOrbit, replayed_period
from pact.common.contracts.commands import UseAttitude, UseOrbitData
from pact.common.contracts.orbit import Attitude, AttitudePlan
from pact.common.contracts.units import Degrees, Seconds

DAY = 86400
HOUR_OF_UPLOADS = 15
FIRST_DAY = dt.date(2026, 1, 15)
SATURDAY, FRIDAY = 5, 4
WEEK = 7
LEAST_AHEAD = 7 * DAY
TURNED_AWAY = math.cos(math.radians(15))


@dataclass(frozen=True, slots=True, kw_only=True)
class Schedule:
    """When one sort of data goes up, and which uploads fail.

    Attributes:
        every_days: Made on every n-th day from 15 January 2026 on; at least 1. What falls on a
            weekend is made on the Friday before.
        delay: How long one that is late waits on the ground before it is sent; not negative.
        late: The days on which it is late; if there are none, it always is. An upload that is not
            late can overtake one that is.
        missing: The days on which it was made but never sent.
    """

    every_days: int
    delay: Seconds
    late: frozenset[dt.date]
    missing: frozenset[dt.date]


@dataclass(frozen=True, slots=True, kw_only=True)
class PlanFaults:
    """What is wrong with the content of every attitude plan.

    Attributes:
        ends_early: By how much each plan is too short. It always keeps one point.
        lacks_turns: Whether plans leave out each turn, from start to end: every time when the nose
            is more than 15 degrees off the direction of flight. The payload then takes the station
            to fly on evenly. A plan that begins in a turn gives the first attitude after it from
            the start, unless none follows.
        yaw: By how much every attitude is wrong, about the station's own axes.
        pitch: The same, after the yaw.
        roll: The same, after yaw and pitch.
    """

    ends_early: Seconds
    lacks_turns: bool
    yaw: Degrees
    pitch: Degrees
    roll: Degrees


@dataclass(frozen=True, slots=True, kw_only=True)
class UploadPlan:
    """All that is sent about the station during a mission.

    Attributes:
        orbit_data: When TLEs go up.
        attitude: When attitude plans go up.
        faults: What is wrong with these plans.
    """

    orbit_data: Schedule
    attitude: Schedule
    faults: PlanFaults


EVERY_WEEKDAY = Schedule(every_days=1, delay=Seconds(0.0), late=frozenset(), missing=frozenset())
NO_FAULTS = PlanFaults(
    ends_early=Seconds(0.0),
    lacks_turns=False,
    yaw=Degrees(0.0),
    pitch=Degrees(0.0),
    roll=Degrees(0.0),
)
NOMINAL = UploadPlan(orbit_data=EVERY_WEEKDAY, attitude=EVERY_WEEKDAY, faults=NO_FAULTS)


@dataclass(frozen=True, slots=True, kw_only=True)
class Upload:
    """One command that the ground has ready.

    Attributes:
        made_at: When its content was fixed.
        sent_at: When it goes to the link, which is never on a weekend.
        command: For the payload.
    """

    made_at: Seconds
    sent_at: Seconds
    command: UseOrbitData | UseAttitude


def weekend_left(moment: Seconds) -> Seconds:
    """Tell how long the link stays down because of a weekend (DAT-027).

    Args:
        moment: In true UTC.

    Returns:
        The time until Monday, 0:00 UTC, on a Saturday or Sunday, and otherwise 0.
    """
    weekday = _date_of(moment).weekday()
    if weekday < SATURDAY:
        return Seconds(0.0)
    return Seconds((WEEK - weekday) * DAY - float(moment) % DAY)


def rest_on_weekends(link: LinkEnd, moment: Seconds, step: Seconds) -> None:
    """Take the link down on a weekend, already at the last step before it.

    Call it at every step, at least once a day. Then nothing arrives on a weekend, but what has
    arrived before can still be read.

    Args:
        link: Either end.
        moment: In true UTC.
        step: Until the next call.
    """
    if left := float(weekend_left(moment)):
        link.interrupt(Seconds(left))
    elif left := float(weekend_left(moment + step)):
        link.interrupt(step + Seconds(left))


def _times(schedule: Schedule, end: Seconds) -> list[Seconds]:
    """List when uploads are made until a moment, and the first time after it."""
    count = (_date_of(end) - FIRST_DAY).days + schedule.every_days + WEEK
    wanted = [FIRST_DAY + dt.timedelta(days=n) for n in range(0, count, schedule.every_days)]
    days = {day - dt.timedelta(days=max(day.weekday() - FRIDAY, 0)) for day in wanted}
    noon = dt.time(HOUR_OF_UPLOADS, tzinfo=dt.UTC)
    times = [Seconds(dt.datetime.combine(day, noon).timestamp()) for day in sorted(days)]
    return times[: sum(at <= end for at in times) + 1]


def _spoiled(plan: AttitudePlan, faults: PlanFaults) -> AttitudePlan:
    """Put the planned faults into an attitude plan."""
    begin = plan.points[0].valid_at
    last = max(begin, plan.points[-1].valid_at - faults.ends_early)
    inside = [point for point in plan.points if point.valid_at <= last]
    told = [
        point for point in inside if not (faults.lacks_turns and _is_turned_away(point.attitude))
    ]
    first, *others = told or inside[:1]
    return AttitudePlan(
        made_at=plan.made_at,
        points=tuple(
            replace(
                point, attitude=turned_by(point.attitude, faults.yaw, faults.pitch, faults.roll)
            )
            for point in (replace(first, valid_at=begin), *others)
        ),
    )


def _is_turned_away(attitude: Attitude) -> bool:
    """Tell whether the nose points more than 15 degrees away from the flight, as only in a turn."""
    return 1 - 2 * (attitude.y**2 + attitude.z**2) < TURNED_AWAY


def _upload(schedule: Schedule, made_at: Seconds, command: UseOrbitData | UseAttitude) -> Upload:
    """Decide when a command goes to the link."""
    is_late = not schedule.late or _date_of(made_at) in schedule.late
    ready_at = made_at + schedule.delay if is_late else made_at
    return Upload(made_at=made_at, sent_at=ready_at + weekend_left(ready_at), command=command)


def _date_of(moment: Seconds) -> dt.date:
    """Give the date in UTC. Midnight is not rounded to, as `datetime` would do."""
    return dt.date(1970, 1, 1) + dt.timedelta(days=math.floor(float(moment) / DAY))


def planned_uploads(orbit: TrueOrbit, plan: UploadPlan, end: Seconds) -> tuple[Upload, ...]:
    """Work out everything that the ground sends about the station until a moment.

    An attitude plan begins with the present attitude. It reaches a day beyond the next one, and at
    least seven days ahead. Orbit data that is not newer than what was sent last is not sent again.

    Args:
        orbit: The replayed one.
        plan: The schedules and all faults.
        end: The last moment at which something is made, in true UTC.

    Returns:
        Every upload since 15 January 2026, in the order in which they go to the link. That can
        also be after the end.

    Raises:
        ValueError: If a schedule is impossible.
    """
    for schedule in (plan.orbit_data, plan.attitude):
        if schedule.every_days < 1 or not float(schedule.delay) >= 0:
            raise ValueError(f"nobody can follow {schedule}")
    uploads: list[Upload] = []
    epoch_at = Seconds(-math.inf)
    for made_at in _times(plan.orbit_data, end)[:-1]:
        data = published_orbit_data(orbit, made_at)
        if data.epoch_at > epoch_at and _date_of(made_at) not in plan.orbit_data.missing:
            uploads.append(_upload(plan.orbit_data, made_at, UseOrbitData(orbit=data)))
            epoch_at = data.epoch_at
    first, last = replayed_period(orbit)
    for made_at, following in pairwise(_times(plan.attitude, end)):
        until = max(made_at + Seconds(LEAST_AHEAD), following + Seconds(DAY))
        if until >= first and made_at <= last and _date_of(made_at) not in plan.attitude.missing:
            attitudes = _spoiled(planned_attitudes(orbit, made_at, until), plan.faults)
            uploads.append(_upload(plan.attitude, made_at, UseAttitude(plan=attitudes)))
    return tuple(sorted(uploads, key=lambda upload: upload.sent_at))


def on_board(uploads: tuple[Upload, ...], moment: Seconds) -> tuple[Upload, ...]:
    """Find what a payload uses that has been listening since 15 January 2026.

    The time that a message travels is left out. As the payload refuses what is older than what it
    has, the last upload to come need not be the one in use.

    Args:
        uploads: As `planned_uploads` gives them.
        moment: The start of a mission.

    Returns:
        The orbit data and the attitude plan in use, as far as there are any.
    """
    sent = [upload for upload in uploads if upload.sent_at <= moment]
    data = [upload for upload in sent if isinstance(upload.command, UseOrbitData)]
    plans = [upload for upload in sent if isinstance(upload.command, UseAttitude)]
    return tuple(max(some, key=lambda upload: upload.made_at) for some in (data, plans) if some)
