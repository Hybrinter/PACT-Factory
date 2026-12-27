"""Tests of the invented link. Times are worked out by hand."""

from dataclasses import replace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.bench.world.clock import SimulatedClock
from pact.bench.world.link import Conditions, LinkEnd, simulated_link
from pact.common.contracts.units import Seconds

GOOD = Conditions(
    delay=Seconds(2.0), bytes_per_second=100, queue_bytes=1000, lost=0.0, damaged=0.0, seed=1
)
MESSAGES = [bytes([number]) * 10 for number in range(200)]


def start(conditions: Conditions) -> tuple[SimulatedClock, LinkEnd, LinkEnd]:
    clock = SimulatedClock(Seconds(0.0), Seconds(0.0))
    return clock, *simulated_link(conditions, clock)


def unread(end: LinkEnd) -> list[bytes]:
    return [data for _ in range(1000) if (data := end.receive()) is not None]


def delivered(conditions: Conditions, *, upwards: bool) -> list[bytes]:
    clock, payload, ground = start(conditions)
    sender, receiver = (ground, payload) if upwards else (payload, ground)
    assert all(sender.send(message) for message in MESSAGES)
    clock.advance(Seconds(1000.0))
    return unread(receiver)


def test_messages_leave_one_after_another() -> None:
    clock, payload, ground = start(GOOD)
    assert payload.send(b"a" * 100)
    assert payload.send(b"b" * 200)
    clock.advance(Seconds(2.875))
    assert ground.receive() is None
    clock.advance(Seconds(0.25))
    assert ground.receive() == b"a" * 100
    clock.advance(Seconds(1.75))
    assert ground.receive() is None
    clock.advance(Seconds(0.25))
    assert ground.receive() == b"b" * 200
    assert ground.receive() is None


@given(st.integers(1, 50), st.integers(1, 1000), st.integers(0, 10), st.integers(1, 100))
def test_size_speed_and_delay_decide_the_arrival(
    size: int, speed: int, delay: int, seed: int
) -> None:
    conditions = replace(GOOD, bytes_per_second=speed, delay=Seconds(float(delay)), seed=seed)
    clock, payload, ground = start(conditions)
    assert payload.send(b"a" * size)
    clock.advance(Seconds((size / speed + delay) * 0.999))
    assert ground.receive() is None
    clock.advance(Seconds((size / speed + delay) * 0.002))
    assert ground.receive() == b"a" * size


def test_a_line_that_rested_starts_at_once() -> None:
    clock, payload, ground = start(GOOD)
    clock.advance(Seconds(50.0))
    assert ground.send(b"a" * 100)
    clock.advance(Seconds(3.0))
    assert unread(payload) == [b"a" * 100]


def test_a_full_queue_takes_no_more_until_enough_has_left() -> None:
    clock, payload, _ = start(replace(GOOD, queue_bytes=100))
    assert payload.send(b"a" * 150)
    assert not payload.send(b"b")
    clock.advance(Seconds(0.5))
    assert not payload.send(b"b")
    clock.advance(Seconds(0.125))
    assert payload.send(b"b")


@given(st.lists(st.binary(max_size=50), max_size=10), st.lists(st.binary(max_size=50), max_size=10))
def test_a_good_link_changes_nothing_in_either_direction(
    down: list[bytes], up: list[bytes]
) -> None:
    clock, payload, ground = start(GOOD)
    assert all(payload.send(message) for message in down)
    assert all(ground.send(message) for message in up)
    clock.advance(Seconds(100.0))
    assert unread(ground) == down
    assert unread(payload) == up


@given(st.integers(1, 100), st.sampled_from(["payload", "ground"]))
def test_an_interruption_loses_what_has_not_arrived(duration: int, by: str) -> None:
    clock, payload, ground = start(GOOD)
    assert ground.send(b"arrived")
    assert payload.send(b"arrived")
    clock.advance(Seconds(3.0))
    assert ground.send(b"under way" * 100)
    assert payload.send(b"under way" * 100)
    (ground if by == "ground" else payload).interrupt(Seconds(float(duration)))
    clock.advance(Seconds(duration - 0.5))
    assert not ground.send(b"refused")
    assert not payload.send(b"refused")
    clock.advance(Seconds(0.5))
    assert ground.send(b"later")
    assert payload.send(b"later")
    clock.advance(Seconds(2.25))
    assert unread(payload) == [b"arrived", b"later"]
    assert unread(ground) == [b"arrived", b"later"]


def test_a_shorter_interruption_does_not_end_a_longer_one() -> None:
    clock, payload, ground = start(GOOD)
    payload.interrupt(Seconds(10.0))
    ground.interrupt(Seconds(1.0))
    clock.advance(Seconds(9.0))
    assert not ground.send(b"refused")


@pytest.mark.parametrize("receiver", ["payload", "ground"])
def test_the_planned_share_is_lost(receiver: str) -> None:
    upwards = receiver == "payload"
    conditions = replace(GOOD, lost=0.25, queue_bytes=10_000)
    arrived = delivered(conditions, upwards=upwards)
    assert 130 <= len(arrived) <= 170
    assert arrived == [message for message in MESSAGES if message in arrived]
    assert arrived == delivered(conditions, upwards=upwards)
    assert arrived != delivered(conditions, upwards=not upwards)
    assert arrived != delivered(replace(conditions, seed=2), upwards=upwards)


def test_damage_turns_over_one_bit_and_loses_nothing() -> None:
    conditions = replace(GOOD, damaged=0.25, queue_bytes=10_000)
    arrived = delivered(conditions, upwards=False)
    changes = [
        int.from_bytes(before) ^ int.from_bytes(after)
        for before, after in zip(MESSAGES, arrived, strict=True)
    ]
    assert {change.bit_count() for change in changes} == {0, 1}
    assert 30 <= sum(change > 0 for change in changes) <= 70
    assert len(set(changes)) > 20


def test_the_same_seed_always_harms_the_same_messages() -> None:
    conditions = replace(GOOD, lost=0.5, damaged=0.5, queue_bytes=10_000)
    down, up = (delivered(conditions, upwards=upwards)[:6] for upwards in (False, True))
    assert [message.hex(" ", 5) for message in down] == [
        "0000000000 0000000000",
        "0103030303 0303030303",
        "05050d0505 0505050505",
        "0707070706 0707070707",
        "0808080808 0808080808",
        "0a0a0a0a0a 0a0a0e0a0a",
    ]
    assert [message.hex(" ", 5) for message in up] == [
        "0303030303 0303030303",
        "0505050505 0505050505",
        "0626060606 0606060606",
        "0707070707 0707070707",
        "0a0a0a0a0a 0a0a0a0a0a",
        "0b0b0b0b0b 0b0b0b0b0b",
    ]


def test_damage_does_not_change_which_messages_are_lost() -> None:
    conditions = replace(GOOD, lost=0.25, queue_bytes=10_000)
    damaged = delivered(replace(conditions, damaged=1.0), upwards=False)
    assert len(damaged) == len(delivered(conditions, upwards=False))
    assert not set(damaged) & set(MESSAGES)


def test_an_empty_message_cannot_be_damaged() -> None:
    clock, payload, ground = start(replace(GOOD, damaged=1.0))
    assert payload.send(b"")
    clock.advance(Seconds(2.0))
    assert ground.receive() == b""


@pytest.mark.parametrize(
    "conditions",
    [
        replace(GOOD, bytes_per_second=0),
        replace(GOOD, queue_bytes=0),
        replace(GOOD, delay=Seconds(-1.0)),
        replace(GOOD, lost=-0.1),
        replace(GOOD, lost=1.1),
        replace(GOOD, damaged=-0.1),
        replace(GOOD, damaged=1.1),
    ],
)
def test_an_impossible_link_is_refused(conditions: Conditions) -> None:
    with pytest.raises(ValueError, match="cannot work"):
        start(conditions)


def test_exact_moments_do_not_depend_on_rounding() -> None:
    clock, payload, ground = start(replace(GOOD, queue_bytes=20))
    clock.advance(Seconds(1.0))
    assert payload.send(b"a" * 20)
    assert not payload.send(b"b")
    clock.advance(Seconds(0.01))
    assert payload.send(b"b" * 27)
    clock.advance(Seconds(2.46))
    assert unread(ground) == [b"a" * 20, b"b" * 27]


def test_a_lost_message_keeps_the_line_as_busy_as_any_other() -> None:
    _, payload, _ = start(replace(GOOD, lost=1.0, queue_bytes=100))
    assert payload.send(b"a" * 100)
    assert not payload.send(b"b")


def test_everything_can_be_lost() -> None:
    assert delivered(replace(GOOD, lost=1.0, queue_bytes=10_000), upwards=True) == []


@pytest.mark.parametrize("duration", [-1.0, float("nan")])
def test_an_interruption_cannot_end_before_it_begins(duration: float) -> None:
    _, payload, _ = start(GOOD)
    with pytest.raises(ValueError, match="cannot be down"):
        payload.interrupt(Seconds(duration))


def test_the_shortest_interruption_only_loses_messages() -> None:
    clock, payload, ground = start(GOOD)
    assert payload.send(b"lost")
    payload.interrupt(Seconds(0.0))
    assert payload.send(b"kept")
    clock.advance(Seconds(3.0))
    assert unread(ground) == [b"kept"]


def test_the_smallest_link_works() -> None:
    clock, payload, ground = start(replace(GOOD, bytes_per_second=1, queue_bytes=1))
    assert payload.send(b"a")
    clock.advance(Seconds(3.0))
    assert ground.receive() == b"a"
