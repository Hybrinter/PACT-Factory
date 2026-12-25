"""Compare the errors that left a function in tests with those its docstring promises.

Naming a class of errors covers its subclasses: a promised `OSError` is kept by a
`FileNotFoundError`. Errors that only stop the program or a generator need no promise. A class
that a test made up counts as the class it is based on, since no docstring can name it.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from codecheck import faults, specs

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

type Lineage = tuple[str, ...]  # the names of an error's class and of all it is based on

PLAIN = "Exception"  # what remains of an error that a test made up from nothing

IGNORED = {"hypothesis", "_pytest"}  # these steer the tests by raising errors
TESTS = {"tests", "conftest"}


def made_up(kind: type) -> bool:
    """Tell whether a class was defined in a test."""
    return any(p in TESTS or p.startswith("test_") for p in kind.__module__.split("."))


def lineage(error: BaseException) -> Lineage:
    """Name the class of an error and its base classes, or nothing if it steers the tests."""
    if type(error).__module__.partition(".")[0] in IGNORED:
        return ()
    return tuple(kind.__name__ for kind in type(error).__mro__ if not made_up(kind))


class Promises:
    """The errors that the docstrings of some files promise."""

    def __init__(self, root: Path, paths: list[str]) -> None:
        """Read the docstring of every function."""
        self.promised: dict[tuple[str, str, int], list[str]] = {}
        self.must_tell: set[tuple[str, str, int]] = set()
        for path in paths:
            tree = ast.parse((root / path).read_text(encoding="utf-8"))
            for item in specs.items(tree):
                if isinstance(item.node, ast.ClassDef):
                    continue
                place = (path, item.name, faults.first_line(item.node))
                names = specs.read_doc(item.node).entries("Raises")
                self.promised[place] = [name.rpartition(".")[2] for name in names]
                if item.public and "override" not in specs.decorators(item.node):
                    self.must_tell.add(place)

    def broken(self, target: faults.Target, seen: set[Lineage]) -> Iterator[str]:
        """Say which promises of a function no test saw kept, and which errors it hides."""
        place = (target.path, target.name, target.line)
        promised = self.promised[place]
        for name in promised:
            if not any(name in error for error in seen):
                yield (
                    f"`{target.name}` promises `{name}` under `Raises:`, but no test sees it; "
                    "test that case, or remove the promise"
                )
        if place not in self.must_tell:
            return
        for error in sorted(seen):
            if PLAIN in error[1:] and not set(promised) & set(error):
                yield (
                    f"`{target.name}` lets `{error[0]}` out in a test without promising it; "
                    f"prevent it, or add `{error[0]}: If ...` under `Raises:`"
                )
