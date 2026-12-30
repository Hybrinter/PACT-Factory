"""The envelopes that travel between the payload and the ground, and their form as bytes.

This is our own format. How the carrier transports it is confidential and kept elsewhere.
The checksum finds damage, not forgery: keeping strangers out is not the task of this format.

An envelope as bytes has four parts:

1. The first 8 bytes of the SHA-256 of all that follows.
2. A line of JSON with the direction, the number, the time and the kind of the body.
3. A line of JSON with the fields of the body.
4. The rest: the bytes of a piece, unchanged, because JSON would make them a third longer.

Each envelope has exactly one form. A reader refuses every other, even if its meaning seems clear.
"""

import functools
import hashlib
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Annotated, TypeAliasType, cast, get_args, get_type_hints

from pydantic import ConfigDict, Field, TypeAdapter

from pact.common.contracts.commands import Command, CommandReply
from pact.common.contracts.health_report import HealthReport
from pact.common.contracts.images import ImageRecord
from pact.common.contracts.messages import EncounterReport
from pact.common.contracts.parcels import Answer, Piece, Question
from pact.common.contracts.units import Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class GroundMessage:
    """Anything that goes up.

    Attributes:
        number: The milliseconds of `sent_at`, or one more than the last number if that is higher.
            It therefore grows even if the ground has lost its records. The payload carries out no
            command twice, so that a repeated one does no harm. Parcels do not need the number.
        sent_at: By the clock on the ground.
        body: A command, or something about a parcel.
    """

    number: int
    sent_at: Seconds
    body: Command | Piece | Question | Answer


@dataclass(frozen=True, slots=True, kw_only=True)
class PayloadMessage:
    """Anything that comes down.

    Attributes:
        number: Grows with each new message, so that the ground notices gaps.
        sent_at: By the clock on board.
        body: A reply, a report or something about a parcel. Which reports and records
            become parcels is still open (DAT-025).
    """

    number: int
    sent_at: Seconds
    body: CommandReply | HealthReport | EncounterReport | ImageRecord | Piece | Question | Answer


if TYPE_CHECKING:
    from _typeshed import DataclassInstance

type Head = tuple[str, Annotated[int, Field(ge=0)], Seconds, str]

DIGEST_LENGTH = 8
DEEPEST = 10


def _parts(hint: object) -> tuple[object, ...]:
    """Open an alias or a union by one step. A record stays as it is."""
    return (hint.__value__,) if isinstance(hint, TypeAliasType) else get_args(hint) or (hint,)


def _kinds(envelope: type) -> "dict[str, type[DataclassInstance]]":
    """Find every record that an envelope may hold, by its name."""
    found: tuple[object, ...] = (get_type_hints(envelope)["body"],)
    for _ in range(DEEPEST):
        found = tuple(part for hint in found for part in _parts(hint))
    return {kind.__name__: kind for kind in cast("tuple[type[DataclassInstance], ...]", found)}


def _raw_field(kind: "type[DataclassInstance]") -> str | None:
    """Name the bytes that travel outside the JSON, if any. The record has to accept none there."""
    hints = get_type_hints(kind)
    return next((field.name for field in fields(kind) if hints[field.name] is bytes), None)


class _Format[Message: (GroundMessage, PayloadMessage)]:
    """How the envelopes of one direction look as bytes."""

    def __init__(self, envelope: type[Message], *, allow_inf_nan: bool) -> None:
        """Prepare the checks of every kind of body.

        Args:
            envelope: Decides the direction, and what a body may be.
            allow_inf_nan: Whether a number may be infinite or not a number at all.
        """
        config = ConfigDict(
            strict=True,
            extra="forbid",
            allow_inf_nan=allow_inf_nan,
            ser_json_inf_nan="constants",
            revalidate_instances="always",
        )
        self._envelope = envelope
        self._head: TypeAdapter[Head] = TypeAdapter(Head.__value__, config=config)
        self._bodies: dict[str, tuple[TypeAdapter[tuple[DataclassInstance]], str | None]] = {
            name: (TypeAdapter(tuple[kind], config=config), _raw_field(kind))
            for name, kind in _kinds(envelope).items()
        }

    def write(self, message: Message) -> bytes:
        """Check an envelope and turn it into bytes."""
        kind = type(message.body).__name__
        if kind not in self._bodies:
            raise ValueError(f"no {self._envelope.__name__} holds a {kind}")
        adapter, raw_field = self._bodies[kind]
        (body,) = adapter.validate_python((message.body,))
        raw = b""
        if raw_field is not None:
            raw = cast("bytes", getattr(body, raw_field))
            body = replace(body, **{raw_field: b""})
        head = self._head.validate_python(
            (self._envelope.__name__, message.number, message.sent_at, kind)
        )
        content = b"\n".join((self._head.dump_json(head), adapter.dump_json((body,)), raw))
        return hashlib.sha256(content).digest()[:DIGEST_LENGTH] + content

    def read(self, data: bytes) -> Message:
        """Take an envelope apart, and refuse it unless it has exactly the form of `write`."""
        content = data[DIGEST_LENGTH:]
        if hashlib.sha256(content).digest()[:DIGEST_LENGTH] != data[:DIGEST_LENGTH]:
            raise ValueError("the message was damaged on its way")
        head, _, rest = content.partition(b"\n")
        text, _, raw = rest.partition(b"\n")
        direction, number, sent_at, kind = self._head.validate_json(head)
        if direction != self._envelope.__name__ or kind not in self._bodies:
            raise ValueError(f"no {self._envelope.__name__} holds a {kind} of a {direction}")
        adapter, raw_field = self._bodies[kind]
        (body,) = adapter.validate_json(text)
        if raw_field is not None:
            body = replace(body, **{raw_field: raw})
        message = self._envelope(number=number, sent_at=sent_at, body=body)
        if self.write(message) != data:
            raise ValueError("the message is not written in the one form that is allowed")
        return message


@functools.cache
def _upwards() -> _Format[GroundMessage]:
    """Prepare the format of what goes up, once."""
    return _Format(GroundMessage, allow_inf_nan=False)


@functools.cache
def _downwards() -> _Format[PayloadMessage]:
    """Prepare the format of what comes down, once."""
    return _Format(PayloadMessage, allow_inf_nan=True)


def write_message(message: GroundMessage | PayloadMessage) -> bytes:
    """Turn an envelope into bytes, with a checksum that reveals damage.

    Args:
        message: For either direction.

    Returns:
        Bytes from which the matching read function gives back an equal envelope.

    Raises:
        ValueError: If a field has the wrong type or a value that its record refuses, or if a
            number that goes up is not finite.
    """
    if isinstance(message, GroundMessage):
        return _upwards().write(message)
    return _downwards().write(message)


def read_ground_message(data: bytes) -> GroundMessage:
    """Check and take apart what arrived on board. Whatever passes is a valid ground message.

    Args:
        data: One whole envelope, exactly as received.

    Returns:
        The envelope, with every field present and of the right type, and every number finite.

    Raises:
        ValueError: If the checksum is wrong, the content is unknown, it is meant for the ground or
            `write_message` would have written it differently.
    """
    return _upwards().read(data)


def read_payload_message(data: bytes) -> PayloadMessage:
    """Check and take apart what arrived on the ground.

    Args:
        data: One whole envelope, exactly as received.

    Returns:
        The envelope, with every field present and of the right type. A number may be infinite or
        not a number, because a report with a failed measurement is better than none.

    Raises:
        ValueError: If the checksum is wrong, the content is unknown, it is meant for the payload
            or `write_message` would have written it differently.
    """
    return _downwards().read(data)
