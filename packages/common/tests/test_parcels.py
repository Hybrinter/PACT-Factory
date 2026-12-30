"""Tests of the sealed form of a parcel, and of what its messages refuse."""

import hashlib
import math
from collections.abc import Callable
from functools import partial

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from pact.common.contracts.parcels import (
    Answer,
    Gap,
    Missing,
    Parcel,
    Piece,
    Question,
    Refusal,
    identify,
    open_parcel,
    seal_parcel,
)
from pact.common.contracts.units import Seconds

ID = "0f" * 32
PARCEL = Parcel(kind="log", created_at=Seconds(1.5), metadata=b"a\nb", file=b"\x00\xff")
SEALED = b'["pact-parcel-1","log",1.5,3]\na\nb\x00\xff'


@given(
    st.builds(
        Parcel,
        kind=st.text(),
        created_at=st.floats(allow_nan=False, allow_infinity=False).map(Seconds),
        metadata=st.binary(),
        file=st.binary(),
    )
)
@example(Parcel(kind="", created_at=Seconds(3), metadata=b"", file=b""))
def test_a_parcel_comes_out_as_it_went_in(parcel: Parcel) -> None:
    assert open_parcel(seal_parcel(parcel)) == parcel


def test_the_sealed_form_is_the_one_described() -> None:
    assert seal_parcel(PARCEL) == SEALED
    assert identify(SEALED) == hashlib.sha256(SEALED).hexdigest()


@given(st.binary(), st.integers(min_value=0), st.integers(1, 255))
def test_any_damage_changes_the_id(sealed: bytes, place: int, change: int) -> None:
    whole = SEALED + sealed
    place %= len(whole)
    damaged = whole[:place] + bytes([whole[place] ^ change]) + whole[place + 1 :]
    assert identify(whole) == hashlib.sha256(whole).hexdigest()
    assert identify(damaged) != identify(whole)


def test_the_same_file_made_later_is_another_parcel() -> None:
    later = Parcel(kind="log", created_at=Seconds(2.5), metadata=b"a\nb", file=b"\x00\xff")
    assert identify(seal_parcel(later)) != identify(SEALED)


@pytest.mark.parametrize(
    ("sealed", "problem"),
    [
        (SEALED.replace(b"parcel-1", b"parcel-2"), "format pact-parcel-2"),
        (SEALED.replace(b",3]", b",6]"), "one form"),
        (SEALED.replace(b",3]", b",-1]"), "greater than or equal to 0"),
        (SEALED.replace(b",3]", b",3.0]"), "valid integer"),
        (SEALED.replace(b"1.5", b"1.50"), "one form"),
        (SEALED.replace(b"1.5", b"NaN"), "finite"),
        (b'["pact-parcel-1","log",1.5,0]', "one form"),
        (b"", "Invalid JSON"),
    ],
)
def test_any_other_form_is_refused(sealed: bytes, problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        open_parcel(sealed)


@pytest.mark.parametrize(
    ("kind", "created_at", "problem"),
    [("log", math.nan, "finite"), ("log", math.inf, "finite"), ("\ud800", 1.5, "surrogates")],
)
def test_what_could_not_be_opened_is_not_sealed(kind: str, created_at: float, problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        seal_parcel(Parcel(kind=kind, created_at=Seconds(created_at), metadata=b"", file=b""))


def test_a_message_may_reach_both_ends_of_a_parcel() -> None:
    whole = Piece(parcel_id=ID, size=3, start=0, data=b"abc")
    last = Piece(parcel_id=ID, size=3, start=2, data=b"c")
    assert (len(whole.data), last.start + len(last.data)) == (3, 3)
    assert Question(parcel_id=ID, size=1).size == 1
    assert Gap(start=0, end=1).end == 1


@pytest.mark.parametrize(
    ("make", "problem"),
    [
        (partial(Piece, parcel_id=ID, size=3, start=-1, data=b""), "no such piece"),
        (partial(Piece, parcel_id=ID, size=3, start=3, data=b""), "no such piece"),
        (partial(Piece, parcel_id=ID, size=3, start=1, data=b"abc"), "no such piece"),
        (partial(Question, parcel_id=ID, size=0), "no parcel has 0 bytes"),
        (partial(Gap, start=-1, end=1), "no gap"),
        (partial(Gap, start=2, end=2), "no gap"),
        (partial(Missing, parcel_id=ID, gaps=()), "misses nothing"),
    ],
)
def test_a_message_that_makes_no_sense_is_refused(make: Callable[[], object], problem: str) -> None:
    with pytest.raises(ValueError, match=problem):
        make()


@pytest.mark.parametrize("wrong", ["", "../" + "0" * 61, "0F" * 32, ID + "\n", ID[1:], "0" + ID])
def test_only_a_digest_can_name_a_parcel(wrong: str) -> None:
    gap = Gap(start=0, end=1)
    for make in (
        partial(Piece, parcel_id=wrong, size=3, start=0, data=b""),
        partial(Question, parcel_id=wrong, size=3),
        partial(Missing, parcel_id=wrong, gaps=(gap,)),
        partial(Refusal, parcel_id=wrong, reason=""),
        partial(Answer, stored=(ID, wrong), missing=(), refused=()),
    ):
        with pytest.raises(ValueError, match="not the id of a parcel"):
            make()
