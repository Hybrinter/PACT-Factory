"""Tests of the records about the station. The two lines are those of USSPACECOM, 1 April 2026."""

import datetime as dt
import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.common.contracts.commands import UseAttitude
from pact.common.contracts.link import GroundMessage, read_ground_message, write_message
from pact.common.contracts.orbit import (
    Attitude,
    AttitudePlan,
    PlannedAttitude,
    read_orbit_data,
)
from pact.common.contracts.units import Seconds

FIRST = "1 25544U 98067A   26091.10102623  .00008862  00000-0  17059-3 0  9992"
SECOND = "2 25544  51.6334 321.5639 0006224 257.9417 102.0874 15.48690056559805"
LEVEL = Attitude(w=1, x=0, y=0, z=0)


def planned(*moments: float) -> tuple[PlannedAttitude, ...]:
    return tuple(PlannedAttitude(valid_at=Seconds(at), attitude=LEVEL) for at in moments)


def checked(line: str) -> str:
    total = sum(
        1 if letter == "-" else int(letter) for letter in line[:68] if letter in "-123456789"
    )
    return line[:68] + str(total % 10)


@pytest.mark.parametrize("text", [f"{FIRST}\n{SECOND}", f"ISS (ZARYA)\r\n{FIRST}\r\n{SECOND}\r\n"])
def test_published_lines_are_taken_over_unchanged(text: str) -> None:
    orbit = read_orbit_data(text)
    assert (orbit.first_line, orbit.second_line) == (FIRST, SECOND)


@pytest.mark.parametrize(
    ("epoch", "seconds"),
    [
        ("26091.10102623", 1775010328.666),
        ("26001.00000000", 1767225600),
        ("24366.50000000", 1735646400),
        ("25001.00000000", 1735689600),
        ("70001.00000000", 0),
        ("57001.00000000", -410227200),
        ("56001.00000000", 2713910400),
    ],
)
def test_the_epoch_is_read_in_utc(epoch: str, seconds: float) -> None:
    first = checked(FIRST[:18] + epoch + FIRST[32:])
    assert float(read_orbit_data(f"{first}\n{SECOND}").epoch_at) == pytest.approx(
        seconds, rel=0, abs=1e-3
    )


@given(
    days=st.integers(min_value=0, max_value=36523),
    share=st.integers(min_value=0, max_value=99_999_999),
    place=st.integers(min_value=0, max_value=68),
    is_second=st.booleans(),
)
def test_every_epoch_is_read_and_every_changed_digit_noticed(
    days: int, share: int, place: int, *, is_second: bool
) -> None:
    epoch = dt.datetime(1957, 1, 1, tzinfo=dt.UTC) + dt.timedelta(days=days)
    first = checked(f"{FIRST[:18]}{epoch:%y%j}.{share:08d}{FIRST[32:]}")
    orbit = read_orbit_data(f"{first}\n{SECOND}")
    assert (orbit.first_line, orbit.second_line) == (first, SECOND)
    assert abs(float(orbit.epoch_at) - epoch.timestamp() - share / 1e8 * 86400) < 1e-3
    lines = [first, SECOND]
    line = lines[is_second]
    if line[place].isdecimal():
        lines[is_second] = f"{line[:place]}{(int(line[place]) + 1) % 10}{line[place + 1 :]}"
        with pytest.raises(ValueError, match="line"):
            read_orbit_data("\n".join(lines))


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("", "not 0"),
        (FIRST, "not 1"),
        (f"a\nb\n{FIRST}\n{SECOND}", "not 4"),
        (f"{FIRST[:68]}\n{SECOND}", "line 1 of the orbit data has 68"),
        (f"{FIRST}\n{SECOND} ", "line 2 of the orbit data has 70"),
        (f"{FIRST[:-1]}²\n{SECOND}", "line 1 of the orbit data"),
        (f"{SECOND}\n{FIRST}", "not line 1"),
        (f"{FIRST}\n{FIRST}", "not line 2"),
        (f"{checked(FIRST.replace('25544', '25545'))}\n{SECOND}", "not line 1 for the station"),
        (f"{FIRST[:-1]}3\n{SECOND}", "line 1 of the orbit data is damaged"),
        (f"{FIRST}\n{SECOND.replace('51.6334', '51.6335')}", "line 2 of the orbit data is damaged"),
        (f"{checked(FIRST.replace('-0', ' 0', 1))[:-1]}2\n{SECOND}", "damaged"),
    ],
)
def test_lines_that_are_not_ours_or_damaged_are_refused(text: str, problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        read_orbit_data(text)


@pytest.mark.parametrize("scale", [1, 1 + 9e-7, 1 - 9e-7])
def test_a_unit_quaternion_is_an_attitude(scale: float) -> None:
    assert Attitude(w=0.5 * scale, x=0.5 * scale, y=-0.5 * scale, z=0.5 * scale).y < 0


@pytest.mark.parametrize("scale", [0, 1 + 2e-6, 1 - 2e-6, math.nan, math.inf])
def test_any_other_quaternion_is_refused(scale: float) -> None:
    with pytest.raises(ValueError, match="no attitude"):
        Attitude(w=0.5 * scale, x=0.5 * scale, y=0.5 * scale, z=0.5 * scale)


@pytest.mark.parametrize("moments", [(), (2, 1), (1, 1), (1, 3, 2), (1, math.nan)])
def test_a_plan_needs_points_in_order(moments: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="at least one point"):
        AttitudePlan(made_at=Seconds(0), points=planned(*moments))


def test_a_plan_travels_as_a_command() -> None:
    plan = AttitudePlan(made_at=Seconds(5), points=planned(5, 10))
    message = GroundMessage(number=1, sent_at=Seconds(5), body=UseAttitude(plan=plan))
    assert read_ground_message(write_message(message)) == message
