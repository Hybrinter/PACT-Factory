"""Reading settings by name, so that a guess cannot fly and no name is misspelled unnoticed.

The files in config/ are TOML. A value there is chosen, or `"assumed 45"`, or `"undecided"`. The end
of a name is its unit, such as `exit_angle_deg`.
"""

import math
from collections.abc import Callable, Mapping
from typing import cast

from pact.common.contracts.units import Unitless

ASSUMED = "assumed "
UNDECIDED = "undecided"
DEEPEST = 3
IN_DEGREES = ("_deg", "_deg_per_s")


def _flat(tables: Mapping[str, object]) -> dict[str, object]:
    """Name each value by the tables around it, as in `imaging.visible.gain`."""
    found = dict(tables)
    for _ in range(DEEPEST):
        opened: dict[str, object] = {}
        for name, value in found.items():
            if isinstance(value, dict):
                inner = cast("dict[str, object]", value)
                opened |= {f"{name}.{key}": inside for key, inside in inner.items()}
            else:
                opened[name] = value
        found = opened
    return found


class SettingsFile:
    """The values of one file, each of which has to be read once."""

    def __init__(self, tables: Mapping[str, object], *, allow_assumed: bool) -> None:
        """Refuse a file with values that nobody has chosen.

        Args:
            tables: What `tomllib` or `json` made of the file.
            allow_assumed: Whether guesses will do, as on the bench. Never for flight.

        Raises:
            ValueError: If a value is undecided, or assumed although that is not allowed. The text
                names all of them.
        """
        self._unread = _flat(tables)
        blocked = [
            name
            for name, value in self._unread.items()
            if value == UNDECIDED or (str(value).startswith(ASSUMED) and not allow_assumed)
        ]
        if blocked:
            raise ValueError(f"nobody has chosen a value for {', '.join(blocked)}")

    def _take(self, name: str) -> tuple[object, bool]:
        """Take out a value, without the mark of a guess, and tell whether it had one."""
        if name not in self._unread:
            raise ValueError(f"the setting `{name}` is missing")
        value = self._unread.pop(name)
        if isinstance(value, str) and value.startswith(ASSUMED):
            return value.removeprefix(ASSUMED), True
        return value, False

    def number[Quantity](self, name: str, unit: Callable[[Unitless], Quantity]) -> Quantity:
        """Read a number and give it its unit.

        Args:
            name: Its place in the file. A value in degrees is converted to radians.
            unit: The type of the result, such as `Seconds`, or `float` for a ratio.

        Returns:
            The value in the unit that formulas expect.

        Raises:
            ValueError: If it is missing, was read before or is not a finite number.
        """
        value, is_guess = self._take(name)
        if type(value) not in ((str,) if is_guess else (int, float)):
            raise ValueError(f"`{name}` has to be a number, not {value!r}")
        number = float(cast("str | float", value))
        if not math.isfinite(number):
            raise ValueError(f"`{name}` has to be finite")
        return unit(math.radians(number) if name.endswith(IN_DEGREES) else number)

    def whole(self, name: str) -> int:
        """Read a number that counts something.

        Args:
            name: Its place in the file.

        Returns:
            The value as it stands there.

        Raises:
            ValueError: If it is missing, was read before or is not a whole number.
        """
        value, is_guess = self._take(name)
        if type(value) is not (str if is_guess else int):
            raise ValueError(f"`{name}` has to be a whole number, not {value!r}")
        return int(value)

    def text(self, name: str) -> str:
        """Read a name or a digest.

        Args:
            name: Its place in the file.

        Returns:
            The value as it stands there.

        Raises:
            ValueError: If it is missing, was read before or is not text.
        """
        value, _ = self._take(name)
        if isinstance(value, str):
            return value
        raise ValueError(f"`{name}` has to be text, not {value!r}")

    def finish(self) -> None:
        """Make sure that nothing in the file was ignored.

        Raises:
            ValueError: If it holds names that nobody has read, for example misspelled ones.
        """
        if self._unread:
            raise ValueError(f"there is no setting {', '.join(self._unread)}")
