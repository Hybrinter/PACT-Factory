"""Tests of parcels on their way, by hand and with a link and drives that fail at random."""

import hashlib
import random
from collections.abc import Iterable
from dataclasses import replace
from itertools import pairwise
from typing import override

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pact.common.contracts.devices import DeviceError, Storage
from pact.common.contracts.parcels import (
    Answer,
    Gap,
    Missing,
    Parcel,
    Piece,
    Question,
    Refusal,
    identify,
    seal_parcel,
)
from pact.common.contracts.units import Seconds
from pact.common.transfers import ParcelMessage, TransferLimits, Transfers, find_gaps

LIMITS = TransferLimits(
    piece_bytes=10,
    question_interval=Seconds(20.0),
    gaps_per_parcel=3,
    parcels_per_answer=2,
    largest_parcel=10_000,
    spare_bytes=0,
    longest_silence=Seconds(1000.0),
)
START = Seconds(0.0)
ROOM_FOR_45 = 2 * 45 + 6 * 32


class PowerCutError(Exception):
    """The computer stopped in the middle of its work."""


class Drive(Storage):
    """Files in memory, with a power cut before a chosen write or deletion."""

    def __init__(self, capacity: int = 10**9) -> None:
        self.files: dict[str, bytes] = {}
        self.capacity = capacity
        self.changes_left: int | None = None
        self.is_broken = False
        self.reads: list[str] = []

    def _answer(self) -> None:
        if self.is_broken:
            raise DeviceError

    def _change(self) -> None:
        self._answer()
        if self.changes_left == 0:
            self.changes_left = None
            raise PowerCutError
        if self.changes_left is not None:
            self.changes_left -= 1

    @override
    def names(self) -> tuple[str, ...]:
        self._answer()
        return tuple(sorted(self.files))

    @override
    def read(self, name: str) -> bytes:
        self._answer()
        self.reads.append(name)
        return self.files[name]

    @override
    def write(self, name: str, data: bytes) -> None:
        self._change()
        if len(data) > self.free_bytes():
            raise DeviceError(name)
        self.files[name] = data

    @override
    def delete(self, name: str) -> None:
        self._change()
        del self.files[name]

    @override
    def free_bytes(self) -> int:
        self._answer()
        return self.capacity - sum(map(len, self.files.values()))

    def kinds(self) -> list[str]:
        return [name.split(".")[0] for name in self.names()]


def noise(seed: int, size: int) -> bytes:
    """Make bytes without a pattern, always the same for a seed."""
    return hashlib.shake_256(str(seed).encode()).digest(size)


def parcel(size: int, created_at: float = 1.0) -> Parcel:
    """Make a parcel with a sealed form of exactly this size."""
    empty = Parcel(kind="log", created_at=Seconds(created_at), metadata=b"", file=b"")
    return replace(empty, file=noise(size, size - len(seal_parcel(empty))))


def spoken(
    end: Transfers, now: float, room: int = 1000, first: tuple[str, ...] = ()
) -> list[ParcelMessage]:
    """Let one side send, over a link that takes a number of messages."""
    said: list[ParcelMessage] = []

    def offer(message: ParcelMessage) -> bool:
        if len(said) == room:
            return False
        said.append(message)
        return True

    end.step(Seconds(now), offer, first)
    return said


def hear(end: Transfers, messages: Iterable[ParcelMessage], now: float = 0.0) -> None:
    for message in messages:
        end.take(message, Seconds(now))


def starts(messages: list[ParcelMessage]) -> list[int]:
    return [message.start for message in messages if isinstance(message, Piece)]


def pair(limits: TransferLimits = LIMITS, capacity: int = 10**9) -> tuple[Transfers, Transfers]:
    here, there = Drive(), Drive(capacity)
    return Transfers(here, here, limits), Transfers(there, there, limits)


@given(
    st.integers(1, 40),
    st.lists(st.tuples(st.integers(0, 39), st.integers(1, 15)), max_size=8),
    st.integers(1, 5),
)
def test_gaps_are_exactly_the_bytes_that_no_range_covers(
    size: int, ranges: list[tuple[int, int]], most: int
) -> None:
    saved = {start: min(start + length, size) for start, length in ranges if start < size}
    covered = {at for start, end in saved.items() for at in range(start, end)}
    gaps = find_gaps(size, saved, size)
    listed = [at for gap in gaps for at in range(gap.start, gap.end)]
    assert listed == [at for at in range(size) if at not in covered]
    assert all(one.end < other.start for one, other in pairwise(gaps))
    assert find_gaps(size, saved, most) == gaps[:most]


def test_a_parcel_travels_and_is_then_let_go() -> None:
    drives = Drive(), Drive()
    sender, receiver = (Transfers(drive, drive, LIMITS) for drive in drives)
    sent = parcel(45)
    parcel_id = sender.send(sent)
    assert parcel_id == identify(seal_parcel(sent))
    said = spoken(sender, 0.0)
    assert starts(said) == [0, 10, 20, 30, 40]
    assert said[5:] == [Question(parcel_id=parcel_id, size=45)]
    assert (sender.confirmed(), receiver.arrived()) == ((), ())
    hear(receiver, said)
    answers = spoken(receiver, 1.0)
    assert answers == [Answer(stored=(parcel_id,), missing=(), refused=())]
    assert receiver.arrived() == (parcel_id,)
    assert receiver.open(parcel_id) == sent
    hear(sender, answers)
    assert sender.confirmed() == (parcel_id,)
    assert spoken(sender, 100.0) == []
    sender.release(parcel_id)
    receiver.release(parcel_id)
    assert (sender.confirmed(), receiver.arrived()) == ((), ())
    assert (drives[0].names(), drives[1].names()) == ((), (f"done.{parcel_id}",))


def test_only_what_is_missing_comes_again() -> None:
    sender, receiver = pair()
    parcel_id = sender.send(parcel(95))
    said = spoken(sender, 0.0)
    hear(receiver, [message for at, message in enumerate(said) if at in {1, 4, 6, 8, 10}])
    (answer,) = spoken(receiver, 1.0)
    gaps = (Gap(start=0, end=10), Gap(start=20, end=40), Gap(start=50, end=60))
    missing = Missing(parcel_id=parcel_id, gaps=gaps)
    assert answer == Answer(stored=(), missing=(missing,), refused=())
    hear(sender, [answer])
    again = spoken(sender, 2.0)
    assert starts(again) == [0, 20, 30, 50]
    assert isinstance(again[-1], Question)
    hear(receiver, again)
    hear(sender, spoken(receiver, 3.0))
    assert starts(spoken(sender, 4.0)) == [70, 90]


def test_an_answer_that_comes_while_pieces_wait_changes_nothing() -> None:
    sender, _ = pair()
    parcel_id = sender.send(parcel(45))
    assert starts(spoken(sender, 0.0, room=2)) == [0, 10]
    missing = Missing(parcel_id=parcel_id, gaps=(Gap(start=0, end=10),))
    hear(sender, [Answer(stored=(), missing=(missing,), refused=())])
    assert starts(spoken(sender, 1.0)) == [20, 30, 40]


def test_a_gap_outside_the_parcel_is_ignored() -> None:
    sender, _ = pair()
    parcel_id = sender.send(parcel(45))
    spoken(sender, 0.0)
    gaps = (Gap(start=40, end=45), Gap(start=40, end=46))
    missing = Missing(parcel_id=parcel_id, gaps=gaps)
    hear(sender, [Answer(stored=(), missing=(missing,), refused=())])
    assert starts(spoken(sender, 1.0)) == [40]


def test_the_question_is_repeated_until_there_is_an_answer() -> None:
    sender, _ = pair()
    parcel_id = sender.send(parcel(45))
    question = Question(parcel_id=parcel_id, size=45)
    assert spoken(sender, 5.0)[-1] == question
    assert spoken(sender, 24.9) == []
    assert spoken(sender, 25.0, room=0) == []
    assert spoken(sender, 25.0) == [question]
    assert spoken(sender, 44.9) == []


def test_important_parcels_go_first() -> None:
    sender, _ = pair()
    ids = [sender.send(parcel(size)) for size in (41, 42, 43)]
    said = spoken(sender, 0.0, first=(ids[2], "unknown", ids[1]))
    order = [message.parcel_id for message in said if isinstance(message, Question)]
    assert order == [ids[2], ids[1], ids[0]]


def test_a_full_link_gets_the_same_message_again() -> None:
    sender, receiver = pair()
    ids = [sender.send(parcel(size)) for size in (41, 42, 43)]
    parts = [spoken(sender, 0.0, room=4) for _ in range(10)]
    said = [message for part in parts for message in part]
    assert said == spoken_by_a_new_one(ids)
    hear(receiver, said)
    assert spoken(receiver, 1.0, room=0) == []
    first = spoken(receiver, 1.0, room=1)
    second = spoken(receiver, 1.0)
    assert [a.stored for a in (*first, *second) if isinstance(a, Answer)] == [
        (ids[0], ids[1]),
        (ids[2],),
    ]
    assert spoken(receiver, 1.0) == []


def spoken_by_a_new_one(ids: list[str]) -> list[ParcelMessage]:
    sender, _ = pair()
    assert [sender.send(parcel(size)) for size in (41, 42, 43)] == ids
    return spoken(sender, 0.0)


def test_a_restarted_sender_goes_on_where_it_was() -> None:
    drive = Drive()
    sender = Transfers(drive, drive, LIMITS)
    parcel_id = sender.send(parcel(95))
    assert starts(spoken(sender, 0.0, room=3)) == [0, 10, 20]
    assert drive.files[f"position.{parcel_id}"] == b"30"
    sender = Transfers(drive, drive, LIMITS)
    assert starts(spoken(sender, 0.0)) == [30, 40, 50, 60, 70, 80, 90]
    sender = Transfers(drive, drive, LIMITS)
    assert spoken(sender, 0.0) == [Question(parcel_id=parcel_id, size=95)]


def test_the_position_also_grows_while_gaps_are_sent() -> None:
    sender_drive = Drive()
    sender = Transfers(sender_drive, sender_drive, LIMITS)
    parcel_id = sender.send(parcel(95))
    spoken(sender, 0.0, room=2)
    refusal = Refusal(parcel_id=parcel_id, reason="full")
    hear(sender, [Answer(stored=(), missing=(), refused=(refusal,))])
    assert sender.refused() == (refusal,)
    missing = Missing(parcel_id=parcel_id, gaps=(Gap(start=0, end=10), Gap(start=20, end=95)))
    hear(sender, [Answer(stored=(), missing=(missing,), refused=())])
    assert sender.refused() == ()
    assert starts(spoken(sender, 1.0, room=3)) == [0, 20, 30]
    sender = Transfers(sender_drive, sender_drive, LIMITS)
    assert starts(spoken(sender, 0.0)) == [40, 50, 60, 70, 80, 90]


def test_the_position_does_not_skip_what_was_never_sent() -> None:
    drive = Drive()
    sender = Transfers(drive, drive, LIMITS)
    parcel_id = sender.send(parcel(95))
    spoken(sender, 0.0, room=2)
    refusal = Refusal(parcel_id=parcel_id, reason="full")
    missing = Missing(parcel_id=parcel_id, gaps=(Gap(start=50, end=95),))
    hear(sender, [Answer(stored=(), missing=(), refused=(refusal,))])
    hear(sender, [Answer(stored=(), missing=(missing,), refused=())])
    assert starts(spoken(sender, 1.0)) == [50, 60, 70, 80, 90]
    assert drive.files[f"position.{parcel_id}"] == b"20"


def test_only_the_parcel_that_is_being_sent_is_in_memory() -> None:
    drive = Drive()
    sender = Transfers(drive, drive, LIMITS)
    one, two = (sender.send(parcel(size)) for size in (95, 94))
    for _ in range(3):
        spoken(sender, 0.0, room=2)
    assert drive.reads == [f"leaving.{one}.95"]
    assert starts(spoken(sender, 0.0, room=1, first=(two,))) == [0]
    assert starts(spoken(sender, 0.0, room=1)) == [60]
    assert drive.reads == [f"leaving.{one}.95", f"leaving.{two}.94", f"leaving.{one}.95"]
    spoken(sender, 0.0)
    missing = Missing(parcel_id=two, gaps=(Gap(start=0, end=10),))
    hear(sender, [Answer(stored=(), missing=(missing,), refused=())])
    assert starts(spoken(sender, 1.0)) == [0]
    assert drive.reads[3:] == [f"leaving.{two}.94"] * 2


@pytest.mark.parametrize("note", [b"", b"x", b"-1", b"96", b"9" * 30])
def test_a_damaged_position_only_costs_time(note: bytes) -> None:
    drive = Drive()
    sender = Transfers(drive, drive, LIMITS)
    parcel_id = sender.send(parcel(95))
    spoken(sender, 0.0)
    drive.files[f"position.{parcel_id}"] = note
    assert starts(spoken(Transfers(drive, drive, LIMITS), 0.0))[0] == 0


def test_a_restarted_receiver_keeps_its_pieces() -> None:
    drive = Drive()
    sender, _ = pair()
    parcel_id = sender.send(parcel(45))
    said = spoken(sender, 0.0)
    hear(Transfers(drive, drive, LIMITS), said[:3])
    receiver = Transfers(drive, drive, LIMITS)
    hear(receiver, said[3:])
    assert spoken(receiver, 1.0) == [Answer(stored=(parcel_id,), missing=(), refused=())]


def test_other_files_on_the_drive_are_left_alone() -> None:
    drive = Drive()
    others = {"leaving.txt": b"1", "position.abc": b"2", f"arrived.{'g' * 64}": b"3", "image": b"4"}
    drive.files |= others
    ends = Transfers(drive, drive, LIMITS)
    assert (ends.arrived(), spoken(ends, 0.0)) == ((), [])
    assert drive.files == others


def test_pieces_of_another_length_fit_together() -> None:
    sender, receiver = pair()
    wide, _ = pair(replace(LIMITS, piece_bytes=25))
    parcel_id = sender.send(parcel(95))
    wide.send(parcel(95))
    hear(receiver, spoken(sender, 0.0, room=3))
    hear(receiver, spoken(wide, 0.0))
    hear(receiver, spoken(sender, 0.0))
    assert receiver.arrived() == ()
    hear(sender, spoken(receiver, 1.0))
    assert receiver.arrived() == sender.confirmed() == (parcel_id,)


def test_a_longer_piece_replaces_a_shorter_one() -> None:
    drive = Drive()
    short, _ = pair()
    wide, _ = pair(replace(LIMITS, piece_bytes=25))
    parcel_id = short.send(parcel(95))
    wide.send(parcel(95))
    receiver = Transfers(drive, drive, LIMITS)
    first, longer = spoken(short, 0.0, room=1), spoken(wide, 0.0, room=1)
    hear(receiver, first + longer + first)
    assert drive.names() == (f"piece.{parcel_id}.95.0.25",)
    drive.files[f"piece.{parcel_id}.95.0.10"] = b"left by a power cut"
    receiver = Transfers(drive, drive, LIMITS)
    assert drive.names() == (f"piece.{parcel_id}.95.0.25",)


def test_a_piece_that_the_drive_damaged_comes_again() -> None:
    drive = Drive()
    sender, _ = pair()
    receiver = Transfers(drive, drive, LIMITS)
    parcel_id = sender.send(parcel(45))
    hear(receiver, spoken(sender, 0.0))
    for name, wrong in (
        (f"piece.{parcel_id}.45.10.20", b"?"),
        (f"piece.{parcel_id}.45.40.45", b""),
    ):
        drive.files[name] = wrong + drive.files[name][1:]
    (answer,) = spoken(receiver, 1.0)
    gaps = (Gap(start=10, end=20), Gap(start=40, end=45))
    assert answer == Answer(
        stored=(), missing=(Missing(parcel_id=parcel_id, gaps=gaps),), refused=()
    )
    hear(sender, [answer])
    hear(receiver, spoken(sender, 2.0))
    hear(sender, spoken(receiver, 3.0))
    assert sender.confirmed() == (parcel_id,)


def test_nothing_is_stored_that_does_not_match_its_id() -> None:
    drive = Drive()
    receiver = Transfers(drive, drive, LIMITS)
    wrong_id = "0" * 64
    data = b"0123456789"
    hear(receiver, [Piece(parcel_id=wrong_id, size=10, start=0, data=data)])
    hear(receiver, [Question(parcel_id=wrong_id, size=10)])
    missing = Missing(parcel_id=wrong_id, gaps=(Gap(start=0, end=10),))
    assert spoken(receiver, 0.0) == [Answer(stored=(), missing=(missing,), refused=())]
    assert drive.names() == ()


def test_a_damaged_copy_is_not_sent() -> None:
    drive = Drive()
    sender = Transfers(drive, drive, LIMITS)
    sent = parcel(45)
    parcel_id = sender.send(sent)
    name = f"leaving.{parcel_id}.45"
    good = drive.files[name]
    drive.files[name] = good[:-1] + bytes([good[-1] ^ 1])
    assert spoken(sender, 0.0) == []
    assert spoken(sender, 50.0) == []
    assert sender.damaged() == (parcel_id,)
    sender.cancel(parcel_id)
    assert (sender.damaged(), drive.names()) == ((), ())
    sender.send(sent)
    assert starts(spoken(sender, 60.0)) == [0, 10, 20, 30, 40]
    assert sender.damaged() == ()


@given(st.integers(41, 200))
def test_a_cancelled_parcel_is_gone_and_never_sent(size: int) -> None:
    drive = Drive()
    sender = Transfers(drive, drive, LIMITS)
    sender.cancel(sender.send(parcel(size)))
    assert drive.names() == ()
    assert spoken(sender, 0.0) == []


def test_a_parcel_that_is_stored_needs_no_good_copy() -> None:
    drive = Drive()
    sender = Transfers(drive, drive, LIMITS)
    parcel_id = sender.send(parcel(45))
    drive.files[f"leaving.{parcel_id}.45"] = b""
    spoken(sender, 0.0)
    refusal = Refusal(parcel_id=parcel_id, reason="full")
    hear(sender, [Answer(stored=(), missing=(), refused=(refusal,))])
    hear(sender, [Answer(stored=(parcel_id,), missing=(), refused=())])
    assert (sender.confirmed(), sender.damaged(), sender.refused()) == ((parcel_id,), (), ())


def test_without_room_the_receiver_says_so_once_and_the_sender_waits() -> None:
    sender, receiver = pair(capacity=ROOM_FOR_45 - 1)
    parcel_id = sender.send(parcel(45))
    said = spoken(sender, 0.0, room=2)
    hear(receiver, said)
    (answer,) = spoken(receiver, 1.0)
    refusal = Refusal(parcel_id=parcel_id, reason="there is no room on the drive")
    assert answer == Answer(stored=(), missing=(), refused=(refusal,))
    hear(receiver, said)
    assert spoken(receiver, 2.0) == []
    hear(sender, [answer], now=2.0)
    assert spoken(sender, 21.9) == []
    again = spoken(sender, 22.0)
    assert again == [Question(parcel_id=parcel_id, size=45)]
    hear(receiver, again)
    assert spoken(receiver, 23.0) == [answer]
    hear(receiver, said)
    assert spoken(receiver, 24.0) == [answer]


@given(st.integers(41, 200), st.integers(-300, 300))
def test_a_parcel_is_refused_exactly_when_it_does_not_fit(size: int, extra: int) -> None:
    pieces = 1 + (size + 9) // 10
    sender, receiver = pair(capacity=max(0, 2 * size + 32 * pieces + extra))
    parcel_id = sender.send(parcel(size))
    hear(receiver, spoken(sender, 0.0))
    hear(sender, spoken(receiver, 0.0))
    assert [refusal.parcel_id for refusal in sender.refused()] == [parcel_id] * (extra < 0)
    assert sender.confirmed() == (parcel_id,) * (extra >= 0)


def test_a_refused_parcel_goes_on_when_there_is_room() -> None:
    drive = Drive(100)
    sender, _ = pair()
    receiver = Transfers(drive, drive, LIMITS)
    parcel_id = sender.send(parcel(45))
    hear(receiver, spoken(sender, 0.0, room=2))
    hear(sender, spoken(receiver, 0.0))
    drive.capacity = ROOM_FOR_45
    hear(receiver, spoken(sender, 20.0))
    hear(sender, spoken(receiver, 20.0))
    hear(receiver, spoken(sender, 21.0))
    hear(sender, spoken(receiver, 21.0))
    assert sender.confirmed() == (parcel_id,)


def test_two_parcels_are_never_begun_with_room_for_one() -> None:
    drive = Drive(2 * ROOM_FOR_45 - 1)
    sender, _ = pair()
    receiver = Transfers(drive, drive, LIMITS)
    ids = [sender.send(parcel(45, created_at)) for created_at in (1.0, 2.0)]
    said = spoken(sender, 0.0)
    hear(receiver, (said[0], said[6]))
    assert drive.kinds() == ["piece"]
    (answer,) = spoken(receiver, 0.0)
    assert isinstance(answer, Answer)
    assert [refusal.parcel_id for refusal in answer.refused] == ids[1:]


def test_spare_room_stays_free() -> None:
    sender, _ = pair()
    drive = Drive(ROOM_FOR_45 + 7)
    parcel_id = sender.send(parcel(45))
    said = spoken(sender, 0.0)
    greedy = Transfers(drive, drive, replace(LIMITS, spare_bytes=8))
    hear(greedy, said)
    assert drive.names() == ()
    modest = Transfers(drive, drive, replace(LIMITS, spare_bytes=7))
    hear(modest, said[:1])
    assert drive.names() == (f"piece.{parcel_id}.45.0.10",)


def test_silent_parcels_make_room_for_new_ones() -> None:
    drive = Drive(600)
    sender, _ = pair()
    receiver = Transfers(drive, drive, LIMITS)
    old, new = (sender.send(parcel(size)) for size in (90, 41))
    said = spoken(sender, 0.0)
    olds = [m for m in said if isinstance(m, Piece) and m.parcel_id == old]
    news = [m for m in said if isinstance(m, Piece) and m.parcel_id == new]
    hear(receiver, list(olds[:3]), now=5.0)
    hear(receiver, list(news[:1]), now=1004.9)
    assert drive.kinds() == ["piece"] * 3
    hear(receiver, list(news[:1]), now=1005.0)
    assert [name.split(".")[1] for name in drive.names()] == [new]
    receiver = Transfers(drive, drive, LIMITS)
    hear(receiver, list(olds[:1]), now=5000.0)
    assert [name.split(".")[1] for name in drive.names()] == [new]
    hear(receiver, list(olds[:1]), now=6000.0)
    assert [name.split(".")[1] for name in drive.names()] == [old]


def test_the_parcel_that_began_first_gets_the_room() -> None:
    drive = Drive(900)
    sender, _ = pair()
    receiver = Transfers(drive, drive, LIMITS)
    first, second, third = (sender.send(parcel(size)) for size in (46, 45, 44))
    said = spoken(sender, 0.0)
    hear(receiver, (said[0], said[6], said[12]))
    drive.capacity = 365
    hear(receiver, said[7:8])
    assert {name.split(".")[1] for name in drive.names()} == {first, second}
    drive.capacity = 368
    hear(receiver, said[1:2])
    assert {name.split(".")[1] for name in drive.names()} == {first, second}
    drive.capacity = 367
    hear(receiver, said[2:3])
    assert {name.split(".")[1] for name in drive.names()} == {first}
    hear(receiver, said[13:14])
    (answer,) = spoken(receiver, 0.0)
    assert isinstance(answer, Answer)
    assert [refusal.parcel_id for refusal in answer.refused] == [third]


def test_a_later_parcel_does_not_push_out_an_earlier_one() -> None:
    drive = Drive(900)
    sender, _ = pair()
    receiver = Transfers(drive, drive, LIMITS)
    first, second = (sender.send(parcel(size)) for size in (46, 45))
    said = spoken(sender, 0.0)
    hear(receiver, (said[0], said[6]))
    drive.capacity = 200
    hear(receiver, said[7:8], now=999.0)
    assert {name.split(".")[1] for name in drive.names()} == {first, second}
    (answer,) = spoken(receiver, 999.0)
    assert isinstance(answer, Answer)
    assert [refusal.parcel_id for refusal in answer.refused] == [second]
    hear(receiver, said[7:8], now=1000.0)
    assert {name.split(".")[1] for name in drive.names()} == {second}


def test_a_parcel_may_be_as_large_as_allowed_and_no_larger() -> None:
    small = replace(LIMITS, largest_parcel=45)
    strict, receiver = pair(small)
    sender, _ = pair()
    strict.send(parcel(45))
    with pytest.raises(ValueError, match="46 bytes is larger"):
        strict.send(parcel(46))
    fits, too_large = sender.send(parcel(45)), sender.send(parcel(46))
    hear(receiver, spoken(sender, 0.0))
    (answer,) = spoken(receiver, 0.0)
    refusal = Refusal(parcel_id=too_large, reason="it is larger than this side accepts")
    assert answer == Answer(stored=(fits,), missing=(), refused=(refusal,))


def test_a_released_parcel_does_not_come_again() -> None:
    drive = Drive()
    sender, _ = pair()
    receiver = Transfers(drive, drive, LIMITS)
    parcel_id = sender.send(parcel(45))
    said = spoken(sender, 0.0)
    hear(receiver, said)
    spoken(receiver, 0.0)
    receiver.release(parcel_id)
    for end in (receiver, Transfers(drive, drive, LIMITS)):
        hear(end, said)
        assert spoken(end, 1.0) == [Answer(stored=(parcel_id,), missing=(), refused=())]
        assert end.arrived() == ()
        assert drive.names() == (f"done.{parcel_id}",)


def test_the_same_parcel_is_not_sent_twice() -> None:
    sender, _ = pair()
    assert sender.send(parcel(45)) == sender.send(parcel(45))
    assert starts(spoken(sender, 0.0)) == [0, 10, 20, 30, 40]
    sender.send(parcel(45))
    assert spoken(sender, 1.0) == []


def test_a_message_that_contradicts_an_earlier_one_changes_nothing() -> None:
    drive = Drive()
    sender, _ = pair()
    receiver = Transfers(drive, drive, LIMITS)
    parcel_id = sender.send(parcel(45))
    hear(receiver, spoken(sender, 0.0, room=1))
    for wrong in (
        Piece(parcel_id=parcel_id, size=46, start=0, data=b"x"),
        Question(parcel_id=parcel_id, size=44),
    ):
        with pytest.raises(ValueError, match="has 45 bytes, not 4"):
            receiver.take(wrong, START)
    assert spoken(receiver, 0.0) == []
    assert len(drive.files) == 1


def test_only_what_is_known_can_be_opened_released_or_cancelled() -> None:
    drive = Drive()
    end = Transfers(drive, drive, LIMITS)
    parcel_id = end.send(parcel(45))
    with pytest.raises(ValueError, match="has arrived"):
        end.open(parcel_id)
    with pytest.raises(ValueError, match="neither here nor confirmed"):
        end.release(parcel_id)
    with pytest.raises(ValueError, match="is being sent"):
        end.cancel("0" * 64)
    assert drive.kinds() == ["leaving"]


def test_a_parcel_damaged_after_its_arrival_is_not_opened() -> None:
    drive = Drive()
    drive.files[f"arrived.{'0' * 64}"] = seal_parcel(parcel(45))
    receiver = Transfers(drive, drive, LIMITS)
    with pytest.raises(ValueError, match="damaged"):
        receiver.open("0" * 64)


def test_a_failing_drive_is_reported() -> None:
    drive = Drive(44)
    sender = Transfers(drive, drive, LIMITS)
    with pytest.raises(DeviceError):
        sender.send(parcel(45))
    assert spoken(sender, 0.0) == []


def test_a_broken_drive_is_never_hidden() -> None:
    drive = Drive()
    end = Transfers(drive, drive, LIMITS)
    other, _ = pair()
    arrived = other.send(parcel(45))
    hear(end, spoken(other, 0.0))
    spoken(end, 0.0)
    leaving = end.send(parcel(44))
    piece = Piece(parcel_id="0" * 64, size=9, start=0, data=b"x")
    drive.is_broken = True
    for action in (
        lambda: Transfers(drive, drive, LIMITS),
        lambda: end.open(arrived),
        lambda: end.release(arrived),
        lambda: end.cancel(leaving),
        lambda: end.take(piece, START),
        lambda: spoken(end, 1.0),
    ):
        with pytest.raises(DeviceError):
            action()
    drive.is_broken = False
    end.release(arrived)
    assert starts(spoken(end, 2.0)) == [0, 10, 20, 30, 40]


@pytest.mark.parametrize(
    ("name", "wrong", "least"),
    [
        ("piece_bytes", 0, 1),
        ("gaps_per_parcel", 0, 1),
        ("parcels_per_answer", 0, 1),
        ("largest_parcel", 0, 1),
        ("spare_bytes", -1, 0),
        ("question_interval", 0.0, 0.1),
        ("question_interval", float("nan"), 0.1),
        ("longest_silence", -0.1, 0.0),
        ("longest_silence", float("nan"), 0.0),
    ],
)
def test_limits_without_sense_are_refused(name: str, wrong: float, least: float) -> None:
    values = {field: getattr(LIMITS, field) for field in LIMITS.__slots__}
    TransferLimits(**values | {name: least})
    with pytest.raises(ValueError, match="too s"):
        TransferLimits(**values | {name: wrong})


class World:
    """Two sides with everything that can go wrong between and in them, until it calms down."""

    def __init__(self, chance: random.Random) -> None:
        self.random = chance
        self.lost = self.random.choice([0.0, 0.05, 0.3])
        self.cuts = self.random.choice([0.0, 0.03])
        self.damage = self.random.choice([0.0, 0.02])
        self.is_calm = False
        self.limits = replace(
            LIMITS,
            piece_bytes=self.random.choice([50, 90, 400]),
            question_interval=Seconds(self.random.choice([5.0, 20.0, 100.0])),
            longest_silence=Seconds(300.0),
        )
        self.drives = (Drive(), Drive(self.random.choice([10**9, 2500])))
        self.ends = [self.start(0), self.start(1)]
        self.under_way: list[tuple[int, int, ParcelMessage]] = []
        self.numbers: dict[str, int] = {}
        self.opened: set[int] = set()
        self.time = 0

    def start(self, side: int) -> Transfers:
        self.drives[side].changes_left = None
        return Transfers(self.drives[side], self.drives[side], self.limits)

    def original(self, number: int) -> Parcel:
        """Make the content anew, as a program would that still has the original."""
        return Parcel(
            kind="log",
            created_at=Seconds(float(self.time)),
            metadata=noise(number, (60, 0, 3)[number % 3]),
            file=noise(-number, (700, 300, 1, 0, 350)[number % 5]),
        )

    def send(self, number: int) -> None:
        sent = self.original(number)
        self.numbers[identify(seal_parcel(sent))] = number
        self.ends[0].send(sent)

    def offer(self, side: int, message: ParcelMessage) -> bool:
        if self.random.random() < 0.3:
            return False
        for _ in range(self.random.choice([1, 1, 1, 2])):
            if self.is_calm or self.random.random() >= self.lost:
                delay = self.random.choice([1, 1, 3, 60])
                self.under_way.append((self.time + delay, 1 - side, message))
        return True

    def disturb(self, side: int) -> None:
        """Plan a power cut in the middle of the next work, or turn over a bit on the drive."""
        drive = self.drives[side]
        if self.random.random() < self.cuts:
            drive.changes_left = self.random.randint(0, 3)
        names = [name for name in drive.names() if name.startswith(("piece", "leaving"))]
        if names and self.random.random() < self.damage:
            name = self.random.choice(names)
            damaged = bytearray(drive.files[name])
            damaged[self.random.randrange(len(damaged))] ^= 1 << self.random.randrange(8)
            drive.files[name] = bytes(damaged)

    def work(self, side: int) -> None:
        end = self.ends[side]
        due = [m for m in self.under_way if m[0] <= self.time and m[1] == side]
        self.under_way = [m for m in self.under_way if m not in due]
        for _, _, message in due:
            end.take(message, Seconds(float(self.time)))
        end.step(Seconds(float(self.time)), lambda message: self.offer(side, message))
        assert not {refusal.parcel_id for refusal in end.refused()} & {*end.confirmed()}
        for parcel_id in end.confirmed():
            arrived = self.ends[1].arrived()
            assert parcel_id in arrived or self.numbers[parcel_id] in self.opened
            end.release(parcel_id)
        for parcel_id in end.damaged():
            self.send(self.numbers[parcel_id])
            end.cancel(parcel_id)
        for parcel_id in end.arrived() if self.random.random() < 0.1 else ():
            found, number = end.open(parcel_id), self.numbers[parcel_id]
            expected = self.original(number)
            assert (found.metadata, found.file) == (expected.metadata, expected.file)
            self.opened.add(number)
            end.release(parcel_id)

    def tick(self) -> None:
        self.time += 1
        for side in (0, 1):
            if not self.is_calm:
                self.disturb(side)
            try:
                self.work(side)
            except PowerCutError:
                self.ends[side] = self.start(side)

    def is_done(self) -> bool:
        return not any("leaving" in kind for kind in self.drives[0].kinds())


@settings(deadline=None, max_examples=150)
@given(st.randoms(use_true_random=True), st.integers(1, 5), st.integers(0, 14))
def test_everything_arrives_and_nothing_is_confirmed_too_early(
    chance: random.Random, count: int, first: int
) -> None:
    world = World(chance)
    numbers = range(first, first + count)
    for number in numbers:
        world.send(number)
        world.time += 1
    for _ in range(20_000):
        if world.is_done():
            break
        world.is_calm = world.time > 600
        world.tick()
    assert world.is_done()
    left = {world.numbers[parcel_id] for parcel_id in world.ends[1].arrived()}
    assert world.opened | left == set(numbers)
