"""Tests of what the simulated ground sends about the station, also over the simulated link."""

import datetime as dt
import math
from dataclasses import replace
from functools import cache

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from pact.bench.uploads import (
    EVERY_WEEKDAY,
    NO_FAULTS,
    NOMINAL,
    PlanFaults,
    Schedule,
    Upload,
    UploadPlan,
    _is_turned_away,
    on_board,
    planned_uploads,
    rest_on_weekends,
    weekend_left,
)
from pact.bench.world.attitude import recorded_turns, turned_by
from pact.bench.world.clock import SimulatedClock
from pact.bench.world.flight_records import RecordedAttitude
from pact.bench.world.ground_data import planned_attitudes, published_orbit_data
from pact.bench.world.link import Conditions, simulated_link
from pact.bench.world.orbit import TrueOrbit, replayed_orbit
from pact.common.contracts.commands import UseAttitude, UseOrbitData
from pact.common.contracts.link import GroundMessage, read_ground_message, write_message
from pact.common.contracts.orbit import Attitude, AttitudePlan
from pact.common.contracts.units import Degrees, Seconds

DAY = 86400.0
HOUR = 3600.0
GOOD = Conditions(
    delay=Seconds(2.0), bytes_per_second=10_000, queue_bytes=10**6, lost=0.0, damaged=0.0, seed=1
)


def utc(month: int, day: int, hour: int = 0) -> Seconds:
    return Seconds(dt.datetime(2026, month, day, hour, tzinfo=dt.UTC).timestamp())


def date_of(moment: Seconds) -> dt.datetime:
    return dt.datetime.fromtimestamp(math.floor(float(moment)), dt.UTC)


FIRST, LAST = utc(2, 1), utc(8, 1)
TURNS = st.floats(-180, 180)
PERIOD = st.floats(float(utc(1, 25)), float(LAST)).map(Seconds)


@cache
def orbit() -> TrueOrbit:
    return replayed_orbit()


def only_from(first: Seconds) -> Schedule:
    """Send up nothing before a day, as working out many plans takes long."""
    days = range((date_of(first).date() - dt.date(2026, 1, 15)).days)
    missing = {dt.date(2026, 1, 15) + dt.timedelta(days=day) for day in days}
    return replace(EVERY_WEEKDAY, missing=frozenset(missing))


def plans(uploads: tuple[Upload, ...]) -> dict[Seconds, AttitudePlan]:
    return {u.made_at: u.command.plan for u in uploads if isinstance(u.command, UseAttitude)}


def turns_of(plan: AttitudePlan) -> RecordedAttitude:
    turns = [[p.attitude.w, p.attitude.x, p.attitude.y, p.attitude.z] for p in plan.points]
    return RecordedAttitude(
        moments=np.array([float(p.valid_at) for p in plan.points]),
        turns=np.array(turns),
        is_unseen=np.zeros(len(turns), dtype=np.bool_),
    )


def largest_error(plan: AttitudePlan) -> float:
    """Compare a plan with the record at every minute, in degrees."""
    turns = turns_of(plan)
    moments = np.arange(turns.moments[0], turns.moments[-1], 60)
    aligned = np.einsum(
        "ij,ij->i", recorded_turns(turns, moments), recorded_turns(orbit().attitude, moments)
    )
    return float(np.degrees(2 * np.arccos(np.clip(np.abs(aligned), 0, 1))).max(initial=0))


@settings(deadline=None)
@given(moment=st.floats(float(utc(1, 15, 7)), float(LAST)).map(Seconds))
def test_nothing_is_known_before_it_came_out(moment: Seconds) -> None:
    found = published_orbit_data(orbit(), moment)
    out = {one.orbit.first_line for one in orbit().element_sets if one.created_at <= moment}
    assert found.first_line in out
    known = [one for one in orbit().element_sets if one.orbit.first_line in out]
    assert found.epoch_at == max(one.orbit.epoch_at for one in known)
    assert Seconds(0.0) < moment - found.epoch_at < Seconds(3 * DAY)


def test_the_later_one_of_two_for_the_same_moment_counts() -> None:
    one, other, *_ = orbit().element_sets
    first = replace(one, created_at=Seconds(10.0), number=5)
    lines = replace(other.orbit, epoch_at=one.orbit.epoch_at)
    same = replace(first, number=6, orbit=lines)
    later = replace(first, created_at=Seconds(20.0), number=1, orbit=lines)
    few = replace(orbit(), element_sets=(same, first))
    assert published_orbit_data(few, Seconds(10.0)) == lines
    more = replace(orbit(), element_sets=(replace(first, number=9), later))
    assert published_orbit_data(more, Seconds(19.0)) == one.orbit
    assert published_orbit_data(more, Seconds(20.0)) == lines
    with pytest.raises(ValueError, match="had come out"):
        published_orbit_data(few, Seconds(9.0))


def test_a_short_plan_keeps_only_the_turn_inside_it() -> None:
    """The station turns and returns between two records outside the requested interval."""
    moments = float(FIRST) + np.arange(5, dtype=np.float64)
    turns = np.zeros((5, 4))
    turns[:, 0] = 1
    turns[2] = [math.cos(0.1), math.sin(0.1), 0, 0]
    record = RecordedAttitude(moments=moments, turns=turns, is_unseen=np.zeros(5, dtype=np.bool_))
    start, stop = FIRST + Seconds(1), FIRST + Seconds(3)
    plan = planned_attitudes(replace(orbit(), attitude=record), start, stop)
    assert [point.valid_at for point in plan.points] == [start, FIRST + Seconds(2), stop]


@settings(deadline=None, max_examples=30)
@example(moment=Seconds(1781403925.0), days=16.921875)
@given(moment=PERIOD, days=st.floats(7, 20))
def test_a_plan_is_the_truth_within_a_quarter_of_a_degree(moment: Seconds, days: float) -> None:
    until = moment + Seconds(days * DAY)
    plan = planned_attitudes(orbit(), moment, until)
    assert plan.made_at == moment
    assert plan.points[0].valid_at == max(moment, FIRST)
    assert plan.points[-1].valid_at == min(until, LAST)
    assert largest_error(plan) < 0.3
    assert len(plan.points) < 120 * days + 60


@pytest.mark.parametrize(
    ("moment", "until"),
    [(utc(1, 20), utc(1, 31)), (utc(8, 2), utc(8, 9)), (utc(3, 2), utc(3, 1))],
)
def test_a_plan_of_nothing_is_refused(moment: Seconds, until: Seconds) -> None:
    with pytest.raises(ValueError, match="nothing is replayed"):
        planned_attitudes(orbit(), moment, until)


@given(moment=PERIOD)
@example(moment=Seconds(1785542399.9999998))
def test_weekends_end_on_monday(moment: Seconds) -> None:
    left = weekend_left(moment)
    if date_of(moment).weekday() < 5:
        assert left == 0
    else:
        end = date_of(moment + left + Seconds(1e-3))
        assert (end.weekday(), end.hour, end.minute) == (0, 0, 0)
        assert Seconds(0.0) < left <= Seconds(2 * DAY)


@settings(deadline=None)
@given(start=st.integers(0, 6 * 24), minutes=st.integers(7, 600))
def test_nothing_arrives_on_weekends_in_either_direction(start: int, minutes: int) -> None:
    begin, step = utc(3, 4) + Seconds(start * HOUR), Seconds(60.0 * minutes)
    clock = SimulatedClock(begin, Seconds(0.0))
    ends = simulated_link(replace(GOOD, delay=Seconds(300.0)), clock)
    arrivals: list[Seconds] = []
    taken: list[Seconds] = []
    for _ in range(int(8 * DAY / float(step))):
        now = clock.true_utc()
        rest_on_weekends(ends[0], now, step)
        arrivals += [now for end in ends for _ in range(9) if end.receive()]
        taken += [now for end in ends if end.send(b"news")]
        clock.advance(step)
    assert not any(date_of(at).weekday() >= 5 for at in taken)
    is_working = {date_of(at).date() for at in taken}
    assert all(date_of(at).weekday() < 5 or date_of(at - step).weekday() < 5 for at in arrivals)
    assert {day.weekday() for day in is_working} == {0, 1, 2, 3, 4}


def test_what_arrived_before_the_weekend_can_still_be_read() -> None:
    clock = SimulatedClock(utc(3, 6, 23), Seconds(0.0))
    payload, ground = simulated_link(GOOD, clock)
    assert ground.send(b"on Friday")
    clock.advance(Seconds(HOUR / 2))
    rest_on_weekends(ground, clock.true_utc(), Seconds(HOUR))
    assert not ground.send(b"too late")
    clock.advance(Seconds(DAY))
    assert payload.receive() == b"on Friday"
    clock.advance(Seconds(DAY + HOUR / 2 - 1))
    assert not payload.send(b"on Sunday")
    clock.advance(Seconds(1.0))
    assert payload.send(b"on Monday")


def test_everything_goes_up_every_weekday() -> None:
    uploads = planned_uploads(orbit(), NOMINAL, utc(2, 20, 15))
    assert all(upload.sent_at == upload.made_at for upload in uploads)
    made = plans(uploads)
    days = [date_of(at) for at in made]
    expected = [*range(26, 31), *range(2, 7), *range(9, 14), *range(16, 21)]
    assert [day.day for day in days] == expected
    assert {day.hour for day in days} == {15}
    for at, plan in made.items():
        assert plan == planned_attitudes(orbit(), at, at + Seconds(7 * DAY))
    data = [u for u in uploads if isinstance(u.command, UseOrbitData)]
    for upload in data:
        assert isinstance(upload.command, UseOrbitData)
        assert upload.command.orbit == published_orbit_data(orbit(), upload.made_at)
    epochs = [u.command.orbit.epoch_at for u in data if isinstance(u.command, UseOrbitData)]
    assert epochs == sorted(set(epochs))
    assert date_of(data[0].made_at) == dt.datetime(2026, 1, 15, 15, tzinfo=dt.UTC)


@settings(deadline=None, max_examples=30)
@given(every=st.integers(1, 21), late=st.integers(0, 200), end=st.integers(20, 40))
def test_a_schedule_can_be_rarer_and_later(every: int, late: int, end: int) -> None:
    schedule = replace(EVERY_WEEKDAY, every_days=every, delay=Seconds(late * HOUR))
    until = utc(1, 1) + Seconds(end * DAY)
    few = replace(orbit(), element_sets=orbit().element_sets[::40])
    uploads = planned_uploads(few, replace(NOMINAL, attitude=schedule), until)
    due = [dt.date(2026, 1, 15) + dt.timedelta(days=n) for n in range(0, 60, every)]
    fridays = [day - dt.timedelta(days=max(day.weekday() - 4, 0)) for day in due]
    wanted = sorted({day for day in fridays if day < date_of(until).date()})
    made = plans(uploads)
    held = [
        day
        for day, following in zip(wanted, [*wanted[1:], None], strict=True)
        if day >= dt.date(2026, 1, 25) or (following and following >= dt.date(2026, 1, 31))
    ]
    assert set(held) <= {date_of(at).date() for at in made} <= set(wanted)
    for upload in uploads:
        if isinstance(upload.command, UseAttitude):
            ready = upload.made_at + schedule.delay
            assert upload.sent_at == ready + weekend_left(ready)
            assert upload.command.plan.points[-1].valid_at - upload.made_at >= Seconds(
                max(7.0, every - 1) * DAY
            )
    assert [u.sent_at for u in uploads] == sorted(u.sent_at for u in uploads)


@pytest.mark.parametrize(
    "schedule",
    [
        replace(EVERY_WEEKDAY, every_days=0),
        replace(EVERY_WEEKDAY, delay=Seconds(-1.0)),
        replace(EVERY_WEEKDAY, delay=Seconds(np.nan)),
    ],
)
def test_an_impossible_schedule_is_refused(schedule: Schedule) -> None:
    for plan in (replace(NOMINAL, orbit_data=schedule), replace(NOMINAL, attitude=schedule)):
        with pytest.raises(ValueError, match="nobody can follow"):
            planned_uploads(orbit(), plan, utc(1, 20))


def test_missing_uploads_are_not_replaced() -> None:
    gone = replace(EVERY_WEEKDAY, missing=frozenset({dt.date(2026, 2, 3)}))
    nominal = planned_uploads(orbit(), NOMINAL, utc(2, 6))
    for plan in (replace(NOMINAL, orbit_data=gone), replace(NOMINAL, attitude=gone)):
        found = planned_uploads(orbit(), plan, utc(2, 6))
        lost = [upload for upload in nominal if upload not in found]
        assert [date_of(upload.made_at).date() for upload in lost] == [dt.date(2026, 2, 3)]
        assert isinstance(lost[0].command, UseOrbitData) == (plan.orbit_data is gone)
        assert len(found) == len(nominal) - 1


def test_a_missing_tle_goes_up_on_the_next_day_if_none_is_newer() -> None:
    one, other, *_ = orbit().element_sets
    known = (
        replace(one, created_at=Seconds(0.0)),
        replace(other, created_at=utc(1, 20), orbit=replace(other.orbit, epoch_at=utc(1, 20))),
    )
    gone = replace(EVERY_WEEKDAY, missing=frozenset({dt.date(2026, 1, 20)}))
    plan = replace(NOMINAL, orbit_data=gone)
    uploads = planned_uploads(replace(orbit(), element_sets=known), plan, utc(1, 23))
    assert [upload.made_at for upload in uploads] == [utc(1, 15, 15), utc(1, 21, 15)]


def test_a_blind_plan_that_begins_in_a_turn_says_nothing_of_it() -> None:
    made_at = utc(3, 24, 15)
    few = replace(NOMINAL, attitude=only_from(made_at))
    blind = replace(few, faults=replace(NO_FAULTS, lacks_turns=True))
    good, bad = (
        plans(planned_uploads(orbit(), plan, made_at))[made_at].points for plan in (few, blind)
    )
    assert _is_turned_away(good[0].attitude)
    assert not any(_is_turned_away(point.attitude) for point in bad)
    assert bad[0].valid_at == good[0].valid_at
    assert set(bad[1:]) <= set(good)
    usual = [point.valid_at for point in good if not _is_turned_away(point.attitude)]
    assert Seconds(0.4 * DAY) < usual[0] - made_at < Seconds(0.6 * DAY)
    short = replace(NO_FAULTS, lacks_turns=True, ends_early=Seconds(90 * DAY))
    (only,) = plans(planned_uploads(orbit(), replace(few, faults=short), made_at))[made_at].points
    assert only == good[0]


def test_a_plan_can_be_short_blind_or_wrong() -> None:
    made_at = utc(3, 23, 15)

    def plan(faults: PlanFaults) -> AttitudePlan:
        few = replace(NOMINAL, attitude=only_from(made_at), faults=faults)
        return plans(planned_uploads(orbit(), few, made_at))[made_at]

    good = plan(NO_FAULTS)
    assert largest_error(good) < 0.3
    short = plan(replace(NO_FAULTS, ends_early=Seconds(5 * DAY)))
    assert short.points == good.points[: len(short.points)]
    assert good.points[len(short.points)].valid_at > made_at + Seconds(2 * DAY)
    assert short.points[-1].valid_at <= made_at + Seconds(2 * DAY)
    assert plan(replace(NO_FAULTS, ends_early=Seconds(90 * DAY))).points == good.points[:1]

    def away(some: AttitudePlan) -> int:
        return sum(abs(p.attitude.z) > 0.9 for p in some.points)

    blind = plan(replace(NO_FAULTS, lacks_turns=True))
    assert away(good) > 10
    assert away(blind) == 0
    assert set(blind.points) <= set(good.points)
    assert blind.points[-1] == good.points[-1]
    assert largest_error(blind) > 90
    wrong = plan(replace(NO_FAULTS, yaw=Degrees(2.0)))
    assert [p.valid_at for p in wrong.points] == [p.valid_at for p in good.points]
    assert largest_error(wrong) == pytest.approx(2, abs=0.3)
    leaning = plan(replace(NO_FAULTS, pitch=Degrees(3.0), roll=Degrees(4.0)))
    assert largest_error(leaning) == pytest.approx(5, abs=0.3)


@given(yaw=TURNS, pitch=TURNS, roll=TURNS)
def test_turned_away_means_15_degrees_off_the_flight(yaw: float, pitch: float, roll: float) -> None:
    level = Attitude(w=1, x=0, y=0, z=0)
    attitude = turned_by(level, Degrees(yaw), Degrees(pitch), Degrees(roll))
    forward = math.cos(math.radians(yaw)) * math.cos(math.radians(pitch))
    limit = math.cos(math.radians(15))
    if abs(forward - limit) > 1e-9:
        assert _is_turned_away(attitude) == (forward < limit)


@settings(deadline=None)
@given(late=st.integers(0, 10), moment=st.integers(0, 20))
def test_the_newest_content_that_has_come_is_in_use(late: int, moment: int) -> None:
    level = Attitude(w=1, x=0, y=0, z=0)
    plan = planned_attitudes(orbit(), FIRST, FIRST + Seconds(60.0))
    assert plan.points[0].attitude != level
    delays = [late, 0, 0]
    uploads = tuple(
        Upload(
            made_at=Seconds(float(made)),
            sent_at=Seconds(float(made + delay)),
            command=UseAttitude(plan=replace(plan, made_at=Seconds(float(made)))),
        )
        for made, delay in zip((5, 8, 11), delays, strict=True)
    )
    come = [u.made_at for u in uploads if u.sent_at <= Seconds(float(moment))]
    found = on_board(uploads, Seconds(float(moment)))
    assert [upload.made_at for upload in found] == ([max(come)] if come else [])


def fly(plan: UploadPlan, start: Seconds, days: int) -> list[tuple[Seconds, Upload | None]]:
    """Send everything over the link. The payload refuses what is older than what it has."""
    step = Seconds(900.0)
    clock = SimulatedClock(start, Seconds(0.0))
    payload, ground = simulated_link(GOOD, clock)
    uploads = planned_uploads(orbit(), plan, start + Seconds(days * DAY))
    waiting = [upload for upload in uploads if upload.sent_at > start]
    in_use = {type(upload.command): upload.made_at for upload in on_board(uploads, start)}
    seen: list[tuple[Seconds, Upload | None]] = []
    for _ in range(int(days * DAY / float(step))):
        now = clock.true_utc()
        rest_on_weekends(ground, now, step)
        for upload in [one for one in waiting if one.sent_at <= now]:
            message = GroundMessage(number=1, sent_at=now, body=upload.command)
            if ground.send(write_message(message)):
                waiting.remove(upload)
        for _ in range(9):
            data = payload.receive()
            if data is None:
                break
            command = read_ground_message(data).body
            (sent,) = [upload for upload in uploads if upload.command == command]
            is_newer = sent.made_at >= in_use.get(type(sent.command), Seconds(0.0))
            if is_newer:
                in_use[type(sent.command)] = sent.made_at
            seen.append((now, sent if is_newer else None))
        clock.advance(step)
    return seen


@pytest.mark.parametrize("start", [utc(2, 1), utc(2, 2), utc(2, 4, 16), utc(7, 27)])
def test_the_real_commands_travel_on_weekdays_only(start: Seconds) -> None:
    seen = fly(replace(NOMINAL, attitude=only_from(start - Seconds(3 * DAY))), start, 5)
    assert all(date_of(at).weekday() < 5 for at, _ in seen)
    assert all(upload and at - upload.made_at <= Seconds(900.0) for at, upload in seen)
    kinds = [type(upload.command) for _, upload in seen if upload]
    assert kinds.count(UseAttitude) == kinds.count(UseOrbitData) >= 3


def test_a_late_plan_is_overtaken_and_refused() -> None:
    late = replace(EVERY_WEEKDAY, delay=Seconds(30 * HOUR), late=frozenset({dt.date(2026, 2, 3)}))
    seen = fly(replace(NOMINAL, attitude=late), utc(2, 3), 3)
    refused = [date_of(at) for at, upload in seen if upload is None]
    assert [(day.day, day.hour) for day in refused] == [(4, 21)]
    plans_taken = [u.made_at for _, u in seen if u and isinstance(u.command, UseAttitude)]
    assert plans_taken == [utc(2, 4, 15), utc(2, 5, 15)]


def test_what_a_delay_pushes_into_the_weekend_goes_up_on_monday() -> None:
    late = replace(NOMINAL, attitude=replace(EVERY_WEEKDAY, delay=Seconds(30 * HOUR)))
    plans_seen = [
        (date_of(at).day, date_of(at).hour)
        for at, u in fly(late, utc(2, 5), 5)
        if u and isinstance(u.command, UseAttitude)
    ]
    assert plans_seen == [(5, 21), (6, 21), (9, 0)]


@pytest.mark.parametrize("start", [utc(2, 1), utc(2, 2), utc(2, 4)])
def test_a_mission_begins_with_what_had_arrived(start: Seconds) -> None:
    uploads = planned_uploads(orbit(), NOMINAL, start)
    data, plan = on_board(uploads, start)
    assert isinstance(data.command, UseOrbitData)
    assert isinstance(plan.command, UseAttitude)
    assert plan.made_at == max(u.made_at for u in uploads)
    assert start - data.command.orbit.epoch_at < Seconds(4 * DAY)
    assert plan.command.plan.points[-1].valid_at > start + Seconds(3 * DAY)
    late = replace(NOMINAL, attitude=replace(EVERY_WEEKDAY, delay=Seconds(6 * DAY)))
    waiting = [u for u in planned_uploads(orbit(), late, start) if u.sent_at > start]
    assert waiting
