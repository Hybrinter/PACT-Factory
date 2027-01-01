"""Make the module of fixed values from the fixed book, config/books/fixed_values.json.

books.py uses this. What the book has to hold stands in tools/flight/fixed_values_schema.toml, with
the type of each value. The payload never reads the book: it imports the module, which is part of
the software. An open value gives no constant, so that no code can use an invented one by accident.
"""

from __future__ import annotations

import tomllib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

NAME = "fixed_values"
BOOK = f"config/books/{NAME}.json"
REQUIRED = f"tools/flight/{NAME}_schema.toml"
MODULE = f"packages/common/src/pact/common/{NAME}.py"
HEAD = '"""The fixed values, made by `tools/fix.py` from fixed_values.json. Change that book."""'
ANGLES = ("Radians", "RadiansPerSecond")  # the book has them in degrees
PLAIN = ("Unitless", "int")


def required(root: Path) -> dict[str, str]:
    """List every value that the book has to hold, such as `timing.max_stow_duration`."""
    groups = tomllib.loads((root / REQUIRED).read_text(encoding="utf-8"))
    return {
        f"{group}.{name}": kind for group, kinds in groups.items() for name, kind in kinds.items()
    }


def constant(name: str) -> str:
    """Say how the code calls a value: `MAX_STOW_DURATION` for `timing.max_stow_duration`."""
    return name.rpartition(".")[2].upper()


def expression(value: object, kind: str) -> str:
    """Write a value as Python, with its type."""
    if kind in PLAIN:
        return repr(value)
    return f"{kind}(math.radians({value}))" if kind in ANGLES else f"{kind}({value})"


def module(values: Mapping[str, object], kinds: Mapping[str, str]) -> str:
    """Write the module that holds these values, laid out as ruff does it."""
    lines = [f"{constant(n)}: Final = {expression(v, kinds[n])}" for n, v in values.items()]
    used = {kinds[name] for name in values}
    parts = [HEAD, ""]
    parts += ["import math"] * bool(used & {*ANGLES})
    parts += ["from typing import Final", ""]
    if units := sorted(used - {*PLAIN}):
        parts += [f"from pact.common.contracts.units import {', '.join(units)}", ""]
    return "\n".join([*parts, *lines]) + "\n"
