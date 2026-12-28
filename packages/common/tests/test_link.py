"""Tests of the format of messages. Damaged and forged ones are made by hand."""

import hashlib
import json
import math
import re
from collections.abc import Callable
from dataclasses import fields, is_dataclass, replace
from enum import Enum
from pathlib import Path
from types import UnionType
from typing import TypeAliasType, Union, cast, get_args, get_origin, get_type_hints

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pact.common.contracts.commands import (
    CommandReply,
    EnterSafeMode,
    Outcome,
    SendImages,
    UseConfiguration,
    UseOrbitData,
)
from pact.common.contracts.configuration import read_configuration
from pact.common.contracts.link import (
    GroundMessage,
    PayloadMessage,
    read_ground_message,
    read_payload_message,
    write_message,
)
from pact.common.contracts.orbit import OrbitData
from pact.common.contracts.transfers import Chunk, Receipt
from pact.common.contracts.units import Seconds
from pact.common.settings_file import Purpose, make_card, read_card

type Message = GroundMessage | PayloadMessage

BOOK = Path(__file__).parents[3] / "config" / "flight.json"
CONFIGURATION = read_card(
    make_card(BOOK.read_bytes(), read_configuration, Purpose.TEST),
    read_configuration,
    allow_test=True,
)
READERS: dict[type, Callable[[bytes], Message]] = {
    GroundMessage: read_ground_message,
    PayloadMessage: read_payload_message,
}


def opened(hint: object) -> tuple[object, ...]:
    if isinstance(hint, TypeAliasType):
        return (hint.__value__,)
    if get_origin(hint) in (Union, UnionType):
        return get_args(hint)
    return (hint,)


def members(union: object) -> list[type]:
    found: tuple[object, ...] = (union,)
    for _ in range(10):
        found = tuple(part for hint in found for part in opened(hint))
    return [hint for hint in found if isinstance(hint, type)]


def inside(hint: object) -> tuple[object, ...]:
    if isinstance(hint, type) and is_dataclass(hint):
        return tuple(get_type_hints(hint).values())
    return opened(hint) if opened(hint) != (hint,) else get_args(hint)


def fields_of(body: type) -> set[object]:
    found = set(inside(body))
    for _ in range(20):
        found |= {part for hint in found for part in inside(hint)}
    return found


KINDS = [
    (envelope, kind) for envelope in READERS for kind in members(get_type_hints(envelope)["body"])
]


def messages(envelope: type, kind: type) -> st.SearchStrategy[Message]:
    bodies: st.SearchStrategy[object] = st.from_type(kind)
    if kind is UseConfiguration:
        bodies = st.just(UseConfiguration(configuration=CONFIGURATION))
    times = st.floats()
    if envelope is GroundMessage:
        times = st.floats(allow_nan=False, allow_infinity=False)
        bodies = bodies.filter(lambda body: re.search(r"=-?(nan|inf)\b", repr(body)) is None)
    return cast(
        "st.SearchStrategy[Message]",
        st.builds(envelope, number=st.integers(min_value=0), sent_at=times, body=bodies),
    )


def sealed(content: bytes) -> bytes:
    return hashlib.sha256(content).digest()[:8] + content


def ground(body: object, *, number: int = 7, sent_at: float = 1.5) -> GroundMessage:
    return GroundMessage(number=number, sent_at=Seconds(sent_at), body=cast("EnterSafeMode", body))


CHUNK = ground(Chunk(transfer_id="a", index=3, data=b"one\ntwo\n\x00\xff"))
RECEIPT = ground(Receipt(transfer_id="a", missing=(1, 2), intact=False))


@pytest.mark.parametrize(("envelope", "kind"), KINDS)
@settings(deadline=None)
@given(data=st.data())
def test_every_message_arrives_as_it_was_sent(
    envelope: type, kind: type, data: st.DataObject
) -> None:
    message = data.draw(messages(envelope, kind))
    assert repr(READERS[envelope](write_message(message))) == repr(message)


def test_the_form_is_the_one_described() -> None:
    assert write_message(CHUNK) == sealed(
        b'["GroundMessage",7,1.5,"Chunk"]\n'
        b'[{"transfer_id":"a","index":3,"data":""}]\n'
        b"one\ntwo\n\x00\xff"
    )
    assert write_message(ground(EnterSafeMode())) == sealed(
        b'["GroundMessage",7,1.5,"EnterSafeMode"]\n[{}]\n'
    )


@pytest.mark.parametrize(("envelope", "kind"), KINDS)
def test_nothing_in_a_body_can_be_taken_for_something_else(envelope: type, kind: type) -> None:
    for hint in fields_of(kind):
        records = [member for member in members(hint) if is_dataclass(member)]
        shapes = {frozenset(field.name for field in fields(record)) for record in records}
        assert len(shapes) == len(records), (envelope, hint)
        names = [str(name) for m in members(hint) if issubclass(m, Enum) for name in list(m)]
        assert len(set(names)) == len(names), (envelope, hint)


@given(st.data())
def test_any_damage_is_noticed(data: st.DataObject) -> None:
    whole = write_message(CHUNK)
    place = data.draw(st.integers(0, len(whole) - 1))
    change = data.draw(st.integers(1, 255))
    damaged = whole[:place] + bytes([whole[place] ^ change]) + whole[place + 1 :]
    for wrong in (damaged, whole[:place], whole + b"x"):
        with pytest.raises(ValueError, match="damaged"):
            read_ground_message(wrong)


def test_each_end_refuses_what_is_meant_for_the_other() -> None:
    receipt = Receipt(transfer_id="a", missing=(), intact=True)
    with pytest.raises(ValueError, match="holds a Receipt of a GroundMessage"):
        read_payload_message(write_message(ground(receipt)))
    down = PayloadMessage(number=1, sent_at=Seconds(1.0), body=receipt)
    with pytest.raises(ValueError, match="holds a Receipt of a PayloadMessage"):
        read_ground_message(write_message(down))


HEAD = b'["GroundMessage",7,1.5,"Receipt"]'
BODY = b'[{"transfer_id":"a","missing":[1,2],"intact":false}]'


@pytest.mark.parametrize(
    ("head", "body", "rest", "problem"),
    [
        (HEAD.replace(b"Receipt", b"CommandReply"), BODY, b"", "holds a CommandReply"),
        (HEAD.replace(b"Receipt", b"Nothing"), BODY, b"", "holds a Nothing"),
        (HEAD.replace(b"7", b"-7"), BODY, b"", "greater than or equal to 0"),
        (HEAD.replace(b"7", b"7.0"), BODY, b"", "valid integer"),
        (HEAD.replace(b"7", b'"7"'), BODY, b"", "valid integer"),
        (HEAD.replace(b"1.5", b"NaN"), BODY, b"", "finite"),
        (HEAD.replace(b"1.5", b"Infinity"), BODY, b"", "finite"),
        (HEAD.replace(b"1.5", b"1.50"), BODY, b"", "one form"),
        (HEAD.replace(b"7,", b"7, "), BODY, b"", "one form"),
        (HEAD, BODY.replace(b',"intact":false', b""), b"", "required"),
        (HEAD, BODY.replace(b"false", b'false,"more":1'), b"", "[Uu]nexpected"),
        (HEAD, BODY.replace(b"false", b"0"), b"", "valid boolean"),
        (HEAD, BODY.replace(b"[1,2]", b'["1",2]'), b"", "valid integer"),
        (HEAD, BODY.replace(b"[1,2]", b"[true,2]"), b"", "valid integer"),
        (HEAD, BODY.replace(b'"intact"', b'"intact":true,"intact"'), b"", "one form"),
        (HEAD, BODY.replace(b"[1,2]", b"[1, 2]"), b"", "one form"),
        (HEAD, BODY, b"more", "one form"),
        (HEAD, b"[" * 10_000, b"", "recursion"),
        (HEAD, b"\xff", b"", "Invalid JSON"),
        (HEAD, b"", b"", "Invalid JSON"),
        (b"", b"", b"", "Invalid JSON"),
    ],
)
def test_a_wrong_form_is_refused_even_with_the_right_checksum(
    head: bytes, body: bytes, rest: bytes, problem: str
) -> None:
    assert read_ground_message(sealed(HEAD + b"\n" + BODY + b"\n")) == RECEIPT
    with pytest.raises(ValueError, match=problem):
        read_ground_message(sealed(b"\n".join((head, body, rest))))


def test_bytes_hidden_in_the_text_are_refused() -> None:
    hidden = write_message(CHUNK)[8:].replace(b'"data":""', b'"data":"hidden"')
    with pytest.raises(ValueError, match="one form"):
        read_ground_message(sealed(hidden))


@pytest.mark.parametrize("content", [b"", HEAD, HEAD + b"\n", HEAD + b"\n" + BODY])
def test_a_message_with_too_few_parts_is_refused(content: bytes) -> None:
    with pytest.raises(ValueError, match=r"Invalid JSON|one form"):
        read_ground_message(sealed(content))


def test_the_rules_of_a_record_hold_for_what_arrives() -> None:
    whole = write_message(ground(UseConfiguration(configuration=CONFIGURATION)))
    content = re.sub(rb'"speed_error":[^,}]+', b'"speed_error":1.0', whole[8:])
    assert content != whole[8:]
    with pytest.raises(ValueError, match="the speed error lies from 0 to below 1"):
        read_ground_message(sealed(content))


def orbit(epoch_at: float) -> UseOrbitData:
    return UseOrbitData(
        orbit=OrbitData(first_line="1", second_line="2", epoch_at=Seconds(epoch_at))
    )


@pytest.mark.parametrize(
    ("message", "problem"),
    [
        (ground(orbit(math.nan)), "finite"),
        (ground(orbit(math.inf)), "finite"),
        (ground(orbit(cast("float", "3"))), "valid number"),
        (ground(EnterSafeMode(), sent_at=math.nan), "finite"),
        (ground(EnterSafeMode(), sent_at=-math.inf), "finite"),
        (ground(EnterSafeMode(), number=-1), "greater than or equal to 0"),
        (ground(SendImages(image_ids=("\ud800",))), "surrogates"),
        (ground(CommandReply(number=1, outcome=Outcome.DONE, reason="")), "no GroundMessage"),
    ],
)
def test_nothing_leaves_that_the_other_end_would_refuse(
    message: GroundMessage, problem: str
) -> None:
    with pytest.raises(ValueError, match=problem):
        write_message(message)


def test_a_whole_number_of_seconds_is_sent_as_a_time() -> None:
    message = ground(orbit(3), sent_at=2)
    assert read_ground_message(write_message(message)) == message


def test_a_failed_measurement_still_comes_down() -> None:
    message = PayloadMessage(
        number=1, sent_at=Seconds(math.nan), body=cast("Receipt", RECEIPT.body)
    )
    assert math.isnan(read_payload_message(write_message(message)).sent_at)


def test_a_chunk_grows_by_a_few_bytes_only() -> None:
    chunk = Chunk(transfer_id="f" * 32, index=123_456, data=bytes(range(256)) * 16)
    message = replace(
        CHUNK, number=1_798_480_000_000, sent_at=Seconds(1_798_480_000.123), body=chunk
    )
    assert len(write_message(message)) <= 4096 + 160
    assert json.loads(write_message(message)[8:].split(b"\n")[1])[0]["data"] == ""
