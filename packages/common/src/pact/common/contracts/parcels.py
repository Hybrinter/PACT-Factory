"""Files with their metadata, and the messages that carry them in either direction.

Whatever has to arrive complete travels as a parcel: one file and its metadata, sealed together.
Nothing that carries a parcel looks inside. What the file and the metadata of each kind of data hold
is decided elsewhere (DAT-025).

The idea is that of acknowledged transfers in the standard CFDP (CCSDS 727.0-B-5, class 2), which
calls a parcel a File Delivery Unit. The form of the bytes is our own and not compatible with it.

A sealed parcel has three parts:

1. A line of JSON with the name of this format, the kind, the time and the length of the metadata.
2. The metadata, unchanged.
3. The file, unchanged.

Each parcel has exactly one sealed form, and the SHA-256 of that form is its id.
"""

import functools
import hashlib
import re
from dataclasses import dataclass
from typing import Annotated

from pydantic import ConfigDict, Field, TypeAdapter

from pact.common.contracts.units import Seconds

FORMAT = "pact-parcel-1"


@dataclass(frozen=True, slots=True, kw_only=True)
class Parcel:
    """One file and what has to be known about it. Neither can arrive without the other.

    Attributes:
        kind: Tells the receiver who can read the contents, such as "image".
        created_at: When it was made, in UTC. The same file sent again later is so a new parcel.
        metadata: In whatever form its kind prescribes; may be empty.
        file: In whatever form its kind prescribes; may be empty.
    """

    kind: str
    created_at: Seconds
    metadata: bytes
    file: bytes


type Label = tuple[str, str, Seconds, Annotated[int, Field(ge=0)]]


@functools.cache
def _label() -> TypeAdapter[Label]:
    """Prepare the first line of a sealed parcel, once."""
    return TypeAdapter(Label.__value__, config=ConfigDict(strict=True, allow_inf_nan=False))


def seal_parcel(parcel: Parcel) -> bytes:
    """Join a file and its metadata so that they can only travel together.

    Args:
        parcel: Any.

    Returns:
        The bytes from which `open_parcel` gives back an equal parcel.

    Raises:
        ValueError: If a field has the wrong type, the time is not finite or the kind is not valid
            text.
    """
    label = (FORMAT, parcel.kind, parcel.created_at, len(parcel.metadata))
    head = _label().dump_json(_label().validate_python(label))
    return b"\n".join((head, parcel.metadata + parcel.file))


def open_parcel(sealed: bytes) -> Parcel:
    """Take a sealed parcel apart.

    Args:
        sealed: Exactly what `seal_parcel` made.

    Returns:
        The parcel, equal to the one that was sealed.

    Raises:
        ValueError: If the format is unknown, or `seal_parcel` would have written it differently.
    """
    head, _, contents = sealed.partition(b"\n")
    name, kind, created_at, length = _label().validate_json(head)
    if name != FORMAT:
        raise ValueError(f"a parcel in the format {name} cannot be opened")
    parcel = Parcel(
        kind=kind, created_at=created_at, metadata=contents[:length], file=contents[length:]
    )
    if seal_parcel(parcel) != sealed:
        raise ValueError("the parcel is not written in the one form that is allowed")
    return parcel


def identify(sealed: bytes) -> str:
    """Work out the id of a parcel, which also proves that it is undamaged.

    Args:
        sealed: The whole sealed parcel.

    Returns:
        Its SHA-256, as 64 hexadecimal digits in lower case.
    """
    return hashlib.sha256(sealed).hexdigest()


def _check_id(parcel_id: str) -> None:
    """Refuse anything but a digest, because the id becomes part of a file's name."""
    if re.fullmatch(r"[0-9a-f]{64}", parcel_id) is None:
        raise ValueError(f"{parcel_id!r} is not the id of a parcel")


@dataclass(frozen=True, slots=True, kw_only=True)
class Piece:
    """Some bytes of a sealed parcel. The message around it reveals damage on the way.

    Attributes:
        parcel_id: The parcel that it belongs to.
        size: The length of the whole sealed parcel in bytes; at least 1.
        start: The place of the first byte in the sealed parcel, counted from 0.
        data: The bytes themselves. They end within the parcel.
    """

    parcel_id: str
    size: int
    start: int
    data: bytes

    def __post_init__(self) -> None:
        """Refuse a piece that fits no parcel.

        Raises:
            ValueError: If the id is no digest, or the bytes lie outside the parcel.
        """
        _check_id(self.parcel_id)
        if not 0 <= self.start < self.size or self.start + len(self.data) > self.size:
            raise ValueError(f"a parcel of {self.size} bytes has no such piece at {self.start}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Question:
    """Asks the receiver what it still needs. The sender repeats it until the parcel is stored.

    Attributes:
        parcel_id: The parcel in question.
        size: The length of the whole sealed parcel in bytes; at least 1.
    """

    parcel_id: str
    size: int

    def __post_init__(self) -> None:
        """Refuse a question that is about no parcel.

        Raises:
            ValueError: If the id is no digest, or the size is below 1.
        """
        _check_id(self.parcel_id)
        if self.size < 1:
            raise ValueError(f"no parcel has {self.size} bytes")


@dataclass(frozen=True, slots=True, kw_only=True)
class Gap:
    """A range of bytes in a sealed parcel that the receiver does not have.

    Attributes:
        start: The first missing byte, counted from 0.
        end: The first byte after the gap.
    """

    start: int
    end: int

    def __post_init__(self) -> None:
        """Refuse a gap that holds no byte.

        Raises:
            ValueError: If the gap is empty or begins before the parcel.
        """
        if not 0 <= self.start < self.end:
            raise ValueError(f"no gap reaches from {self.start} to {self.end}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Missing:
    """What the receiver still needs of one parcel.

    Attributes:
        parcel_id: The parcel in question.
        gaps: In ascending order, at least one. If there are very many, only the first few.
    """

    parcel_id: str
    gaps: tuple[Gap, ...]

    def __post_init__(self) -> None:
        """Refuse a list that says nothing.

        Raises:
            ValueError: If the id is no digest, or no gap is given.
        """
        _check_id(self.parcel_id)
        if not self.gaps:
            raise ValueError("a parcel without gaps misses nothing")


@dataclass(frozen=True, slots=True, kw_only=True)
class Refusal:
    """Says that the receiver cannot take a parcel now. The sender keeps it and asks again later.

    Attributes:
        parcel_id: The parcel in question.
        reason: One sentence for the operator.
    """

    parcel_id: str
    reason: str

    def __post_init__(self) -> None:
        """Refuse anything that names no parcel.

        Raises:
            ValueError: If the id is no digest.
        """
        _check_id(self.parcel_id)


@dataclass(frozen=True, slots=True, kw_only=True)
class Answer:
    """How things stand with the parcels that the other side asked about.

    Attributes:
        stored: The ids of those that are complete, undamaged and safe on the receiver's drive. Only
            then may the sender delete an original (DAT-002).
        missing: Those of which something is still needed.
        refused: Those that the receiver cannot take now.
    """

    stored: tuple[str, ...]
    missing: tuple[Missing, ...]
    refused: tuple[Refusal, ...]

    def __post_init__(self) -> None:
        """Refuse an answer about something that is no parcel.

        Raises:
            ValueError: If an id is no digest.
        """
        for parcel_id in self.stored:
            _check_id(parcel_id)
