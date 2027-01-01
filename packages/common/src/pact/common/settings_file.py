"""Settings books, which explain every value, and the small settings cards made from them.

A book in config/ gives each setting its unit, status, source and reason. A card holds only names
and values, already in the units that formulas expect, and is all that the payload ever reads. A
test card may hold values that nobody has settled, but a flight card cannot (DAT-012).
"""

import hashlib
import json
import math
import sys
from collections.abc import Callable, Mapping
from enum import StrEnum
from typing import Protocol, cast

from pact.common.contracts.units import Unitless

DEEPEST = 3
IN_DEGREES = ("deg", "deg/s")
SETTLED = "settled"
CARD = {"purpose", "layout", "not_settled", "settings"}


class CardPurpose(StrEnum):
    """What a card may be used for."""

    TEST = "test"
    FLIGHT = "flight"


class Unit[Quantity](Protocol):
    """A type of number, such as `Seconds` or `float`."""

    __name__: str

    def __call__(self, value: Unitless, /) -> Quantity:
        """Mark a plain number as measured in this unit, without converting it.

        Args:
            value: Already in this unit.

        Returns:
            An ordinary float when the program runs; only the type checker sees the unit.
        """
        ...


class CardValues:
    """The values of one card, each of which has to be read once."""

    def __init__(self, values: Mapping[str, object]) -> None:
        """Start with nothing read.

        Args:
            values: Each under its full name, such as `imaging.visible.gain`.
        """
        self._unread = dict(values)
        self._layout: list[str] = []

    def _take(self, name: str, kind: str) -> object:
        """Take out a value, and note how the code understands it."""
        if name not in self._unread:
            raise ValueError(f"the setting `{name}` is missing")
        self._layout.append(f"{name} {kind}")
        return self._unread.pop(name)

    def number[Quantity](self, name: str, unit: Unit[Quantity]) -> Quantity:
        """Read a number and give it its unit.

        Args:
            name: Its full name.
            unit: The type of the result, such as `Seconds`, or `float` for a ratio.

        Returns:
            The value as it stands there. An angle has to be in radians already.

        Raises:
            ValueError: If it is missing, was read before or is not a finite number.
        """
        value = self._take(name, unit.__name__)
        if type(value) not in (int, float):
            raise ValueError(f"`{name}` has to be a number, not {value!r}")
        number = cast("float", value)
        if not abs(number) <= sys.float_info.max:
            raise ValueError(f"`{name}` has to be finite")
        return unit(float(number))

    def whole(self, name: str) -> int:
        """Read a number that counts something.

        Args:
            name: Its full name.

        Returns:
            The value as it stands there.

        Raises:
            ValueError: If it is missing, was read before or is not a whole number.
        """
        value = self._take(name, "int")
        if type(value) is not int:
            raise ValueError(f"`{name}` has to be a whole number, not {value!r}")
        return value

    def text(self, name: str) -> str:
        """Read a name or a digest.

        Args:
            name: Its full name.

        Returns:
            The value as it stands there.

        Raises:
            ValueError: If it is missing, was read before or is not text.
        """
        value = self._take(name, "str")
        if isinstance(value, str):
            return value
        raise ValueError(f"`{name}` has to be text, not {value!r}")

    def finish(self) -> str:
        """Make sure that nothing was ignored, and tell how the code understood it all.

        Returns:
            A short code for all names and units. It changes if one of them does.

        Raises:
            ValueError: If there are names that nobody has read, for example misspelled ones.
        """
        if self._unread:
            raise ValueError(f"there is no setting {', '.join(self._unread)}")
        return hashlib.sha256("\n".join(sorted(self._layout)).encode()).hexdigest()[:12]


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Refuse an object that names something twice, of which Python would drop one."""
    found = dict(pairs)
    if len(found) < len(pairs):
        raise ValueError("a name is there twice")
    return found


def _parse(data: bytes) -> dict[str, object]:
    """Read one JSON object."""
    try:
        found: object = json.loads(data, object_pairs_hook=_unique)
    except RecursionError as error:
        raise ValueError("it is nested too deeply") from error
    if isinstance(found, dict):
        return cast("dict[str, object]", found)
    raise ValueError("it has to be one JSON object")


def _entries(book: Mapping[str, object]) -> dict[str, Mapping[str, object]]:
    """Name each setting of a book by the groups around it."""
    found = {name: cast("Mapping[str, object]", entry) for name, entry in book.items()}
    for _ in range(DEEPEST):
        opened: dict[str, Mapping[str, object]] = {}
        for name, entry in found.items():
            if "status" in entry:
                opened[name] = entry
            else:
                inner = cast("Mapping[str, Mapping[str, object]]", entry)
                opened |= {f"{name}.{key}": inside for key, inside in inner.items()}
        found = opened
    return found


def _exported(entry: Mapping[str, object]) -> object:
    """Pick the value or its stand-in, in the unit that formulas expect."""
    value = entry["bench_value"] if entry["value"] is None else entry["value"]
    return math.radians(cast("float", value)) if entry["unit"] in IN_DEGREES else value


def make_card[Record](
    book: bytes, read: Callable[[CardValues], Record], purpose: CardPurpose
) -> bytes:
    """Make a card from a book that passed the check `settings`.

    Args:
        book: The content of a file in config/.
        read: Reads the record that the book explains, such as `read_flight_settings`.
        purpose: For flight, every value has to be settled.

    Returns:
        JSON with one setting on each line. The same book always gives the same bytes.

    Raises:
        ValueError: If a value may not be used for this purpose, is out of range, or does not
            belong to the record. The text says which.
    """
    entries = _entries(_parse(book))
    not_settled = sorted(name for name, entry in entries.items() if entry["status"] != SETTLED)
    if purpose is CardPurpose.FLIGHT and not_settled:
        raise ValueError(f"not settled: {', '.join(not_settled)}")
    empty = [name for name, e in entries.items() if e["value"] is None and "bench_value" not in e]
    if empty:
        raise ValueError(f"nothing to test with: {', '.join(empty)}")
    values = {name: _exported(entry) for name, entry in sorted(entries.items())}
    file = CardValues(values)
    read(file)
    card = {
        "purpose": purpose,
        "layout": file.finish(),
        "not_settled": not_settled,
        "settings": values,
    }
    return (json.dumps(card, indent=2, allow_nan=False) + "\n").encode()


def read_card[Record](
    data: bytes, read: Callable[[CardValues], Record], *, allow_test: bool
) -> Record:
    """Read a card, and refuse one that is not meant for this software or this use.

    Args:
        data: The whole card.
        read: Reads the record that it holds, such as `read_flight_settings`.
        allow_test: Whether a test card will do. Only a test may say so, never the installed
            program.

    Returns:
        The record, complete and within its ranges.

    Raises:
        ValueError: If the card is damaged, is a test card although that is not allowed, or was
            made for software with other names or units.
    """
    card = _parse(data)
    if card.keys() != CARD or not isinstance(card["settings"], dict):
        raise ValueError("this is not a settings card")
    if card["purpose"] != CardPurpose.FLIGHT and not allow_test:
        raise ValueError("this is not a flight card")
    if card["purpose"] == CardPurpose.FLIGHT and card["not_settled"] != []:
        raise ValueError("a flight card holds values that are not settled")
    file = CardValues(cast("dict[str, object]", card["settings"]))
    record = read(file)
    if file.finish() != card["layout"]:
        raise ValueError("the card was made for software with other units")
    return record
