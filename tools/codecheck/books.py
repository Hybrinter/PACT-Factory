"""Keep the settings books in config/books/ complete, short and true to the code.

    python tools/codecheck/books.py [ROOT]            Check them.
    python tools/codecheck/books.py --write [ROOT]    Copy the meanings from the code, lay out, and
                                                      make the module of fixed values.

A settings book explains every setting of one record in the code: `flight_settings.json` those of
`FlightSettings`. It is nested like the record. JSON has no comments, so each remark needs a field.
The fixed book, `fixed_values.json`, explains what no upload can change. Its meanings are its own,
and tools/flight/fixed_values_schema.toml lists what it has to hold.

READ     The file is JSON that names nothing twice, laid out as `--write` does it.
RECORD   It holds exactly the settings of the record, and the meanings are those of the docstrings.
SHAPE    Each setting has the fields that its status needs, and no others.
LONG     No text is longer than its limit. If one is, keep what matters most.
VALUE    The value fits the type in the code, and the unit is the only one for this setting.
SOURCE   The source says what kind it is and where to find it. What it names exists. A few values
         are settled only by a measurement, whose report is in this repository. A fact in hardware/
         has the same value and unit, and is as certain as the setting.
FIXED    No name of the fixed book is there twice or in a settings card, and the module that the
         software imports is what the book gives.

It cannot tell whether a value is right, or whether a source really says so. The exit code is 0 when
nothing was found, 1 when something was, and 2 when only some of the books exist. It is also 0 while
there is no config/, or neither a fixed book nor its module.
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

# `python -P` leaves out this file's own directory, so that nothing there can hide a library.
sys.path.append(str(Path(__file__).resolve().parents[1]))

from codecheck import decisions, fixed_book, hardware
from codecheck.rules import Finding
from codecheck.scope import is_any

if TYPE_CHECKING:
    from collections.abc import Mapping

CONFIG = "config"
FOLDER = f"{CONFIG}/books"
BESIDE = ("books", "cards")  # all that config/ holds; flight_ready.py judges the cards
# The record that each book explains: its file, and the class there.
RECORDS = {
    "flight": ("packages/common/src/pact/common/contracts/configuration.py", "FlightSettings"),
    "ground": ("packages/ground/src/pact/ground/settings.py", "GroundSettings"),
    "training": ("packages/training/src/pact/training/train.py", "TrainingSettings"),
}
# In this order in the file.
FIELDS = (
    *("meaning", "value", "bench_value", "unit", "status"),
    *("source", "test", "reason", "revisit", "decision"),
)
# The most characters in each text.
LIMITS = {"meaning": 160, "source": 120, "test": 160, "reason": 240, "revisit": 140}
ALWAYS = {"meaning", "value", "unit", "status", "reason"}
NEEDED = {
    "open": ALWAYS | {"revisit"},
    "provisional": ALWAYS | {"source", "revisit"},
    "settled": ALWAYS | {"source"},
}
ALLOWED = {
    "open": {"bench_value", "decision"},
    "provisional": {"test", "decision"},
    "settled": {"test", "revisit", "decision"},
}
GUESS = "assumed"
MEASURED = "measured"
KINDS = ("owner", MEASURED, "simulated", "computed", "document", GUESS)
WEAK = (GUESS, "simulated")
# Wrong, these can delete images or overheat a camera. Only a measurement settles them (DAT-021).
TO_MEASURE = ("flight.storage.reserved_drive_bytes", "flight.imaging.max_camera_duty_share")
NO_UNIT = "none"
UNITS = {
    "Radians": ("deg",),
    "RadiansPerSecond": ("deg/s",),
    "Seconds": ("s",),
    "Pixels": ("px",),
    "Unitless": (NO_UNIT,),
    "str": (NO_UNIT,),
    "int": ("px", NO_UNIT),  # neither is ever converted
}
# Small angles, which their sources give in radians.
IN_RADIANS = ("flight.estimation.*", "flight.pointing.*", "flight.tracking.max_confirmation_angle")

type Fields = dict[str, object]


@dataclass(frozen=True)
class Described:
    """What the code says about one setting."""

    meaning: str
    kind: str  # the type, as written there


def path_of(book: str) -> str:
    """Say where a book is: `config/books/flight_settings.json` for `flight`."""
    return fixed_book.BOOK if book == fixed_book.NAME else f"{FOLDER}/{book}_settings.json"


def unique(pairs: list[tuple[str, object]]) -> Fields:
    """Build an object, but refuse names that are there twice or could pass for a nested one."""
    names = [name for name, _ in pairs]
    if odd := [name for name in names if not name.isidentifier()]:
        raise ValueError(f"`{odd[0]}` has to be a name as in Python, without dots")
    if twice := sorted({name for name in names if names.count(name) > 1}):
        raise ValueError(f"`{twice[0]}` is there twice")
    return dict(pairs)


def refuse(word: str) -> object:
    """Refuse the numbers that Python reads although JSON has none like them."""
    raise ValueError(f"{word} is not a number in JSON")


def read(text: str) -> Fields:
    """Read a book, or raise `ValueError` if it is not one."""
    found: object = json.loads(text, object_pairs_hook=unique, parse_constant=refuse)
    if isinstance(found, dict):
        return cast("Fields", found)
    raise ValueError("the file has to hold one object")


def is_group(value: object) -> bool:
    """Tell whether something holds settings, instead of being one."""
    return (
        isinstance(value, dict)
        and bool(value)
        and all(isinstance(inner, dict) for inner in cast("Fields", value).values())
    )


def settings(book: Fields, place: str = "") -> dict[str, object]:
    """List every setting under its full name, such as `tracking.exit_angle`."""
    found: dict[str, object] = {}
    for name, value in book.items():
        key = f"{place}{name}"
        found |= settings(cast("Fields", value), f"{key}.") if is_group(value) else {key: value}
    return found


def attributes(node: ast.ClassDef) -> dict[str, str]:
    """Read what a docstring says about each attribute, each as one line."""
    _, _, section = inspect.cleandoc(ast.get_docstring(node) or "").partition("\nAttributes:\n")
    entries = re.findall(r"^ {4}(\w+): (.*(?:\n {5,}.*)*)", section, re.MULTILINE)
    return {name: " ".join(text.split()) for name, text in entries}


def described(
    classes: dict[str, ast.ClassDef], record: str, place: str = ""
) -> dict[str, Described]:
    """List what the code says about every setting of a record, and of the records in it."""
    meanings = attributes(classes[record])
    found: dict[str, Described] = {}
    for node in classes[record].body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name, kind = node.target.id, ast.unparse(node.annotation)
            if kind in classes:
                found |= described(classes, kind, f"{place}{name}.")
            else:
                found[f"{place}{name}"] = Described(meanings.get(name, ""), kind)
    return found


def in_code(root: Path, book: str) -> dict[str, Described]:
    """List what the code says about every setting that belongs in a book."""
    path, record = RECORDS[book]
    body = ast.parse((root / path).read_text(encoding="utf-8")).body
    return described({n.name: n for n in body if isinstance(n, ast.ClassDef)}, record)


def expected(root: Path, book: str, there: dict[str, object]) -> dict[str, Described]:
    """List what belongs in a book. Only the fixed book says itself what its values mean."""
    if book != fixed_book.NAME:
        return in_code(root, book)
    meanings = {
        name: str(cast("Fields", value).get("meaning", ""))
        for name, value in there.items()
        if isinstance(value, dict)
    }
    kinds = fixed_book.required(root)
    return {name: Described(meanings.get(name, ""), kind) for name, kind in kinds.items()}


def shape(setting: Fields) -> list[str]:
    """Say which fields are missing, unknown or of the wrong kind."""
    status = setting.get("status")
    if not isinstance(status, str) or status not in NEEDED:
        return [f"`status` has to be one of {', '.join(NEEDED)}"]
    missing = NEEDED[status] - setting.keys()
    extra = setting.keys() - NEEDED[status] - ALLOWED[status]
    found = [f"a value that is {status} needs `{key}`" for key in sorted(missing)]
    found += [f"a value that is {status} has no `{key}`" for key in sorted(extra)]
    texts = [key for key in FIELDS if key in setting and key not in {"value", "bench_value"}]
    found += [
        f"`{key}` has to be text"
        for key in texts
        if not isinstance(setting[key], str) or not str(setting[key]).strip()
    ]
    if status == "open" and setting.get("value") is not None:
        found.append("a value that is open is null; a number for tests goes in `bench_value`")
    return found


def lengths(setting: Fields) -> list[str]:
    """Say which texts are too long."""
    sizes = {key: len(str(setting.get(key, ""))) for key in LIMITS}
    return [
        f"`{key}` has {size} characters; {LIMITS[key]} are allowed"
        for key, size in sizes.items()
        if size > LIMITS[key]
    ]


def units(name: str, kind: str) -> tuple[str, ...]:
    """List the units that a setting may have. Only one that is never converted has a choice."""
    if kind == "int" and name.endswith("_bytes"):
        return ("byte",)
    allowed = UNITS.get(kind, ())
    if is_any(name, IN_RADIANS):
        return tuple(unit.replace("deg", "rad") for unit in allowed)
    return allowed


def fits(value: object, kind: str) -> bool:
    """Tell whether a value has the type that the code expects."""
    if kind in {"int", "str"}:
        return type(value).__name__ == kind
    return type(value) in {int, float} and abs(cast("float", value)) < math.inf


def values(name: str, setting: Fields, kind: str) -> list[str]:
    """Say what is wrong with the value, its stand-in and its unit."""
    allowed = units(name, kind)
    if not allowed:
        return [f"this check knows no unit for the type `{kind}`"]
    given = [key for key in ("value", "bench_value") if key in setting]
    found = [
        f"`{key}` has to be of the type `{kind}`"
        for key in given
        if not fits(setting[key], kind) and not (key == "value" and setting.get("status") == "open")
    ]
    if setting.get("unit") not in allowed:
        found.append(f"`unit` has to be {' or '.join(f'`{unit}`' for unit in allowed)}")
    return found


def weak(book: Fields) -> tuple[list[str], int]:
    """List the settled values of a book that rest on a guess or a simulation, and count all."""
    entries = {name: cast("Fields", s) for name, s in settings(book).items() if isinstance(s, dict)}
    settled = {name: s for name, s in entries.items() if s.get("status") == "settled"}
    kinds = {name: str(s.get("source")).partition(":")[0].strip() for name, s in settled.items()}
    return [name for name, kind in kinds.items() if kind in WEAK], len(settled)


def unmeasured(name: str, setting: Fields) -> list[str]:
    """Say if a value is settled without the measurement that it needs."""
    kind, _, place = (part.strip() for part in str(setting.get("source", "")).partition(":"))
    reported = kind == MEASURED and "/" in place and "://" not in place
    if name not in TO_MEASURE or setting.get("status") != "settled" or reported:
        return []
    return [f"only a measurement settles this: `{MEASURED}: ` and its report in this repository"]


def sources(root: Path, setting: Fields, known: set[str]) -> list[str]:
    """Say what is wrong with the source, and which tests, files and decisions do not exist."""
    kind, _, place = (part.strip() for part in str(setting.get("source", "")).partition(":"))
    found: list[str] = []
    if "source" in setting and kind not in KINDS:
        found.append(f"`source` has to start with one of {', '.join(KINDS)}, then a colon")
    elif "source" in setting and not place and kind != GUESS:
        found.append(f"`source` has to say where it was {kind}, after a colon")
    file = place.split("#")[0].split(" ")[0]
    if "/" in file and "://" not in file and not (root / file).is_file():
        found.append(f"there is no file `{file}`")
    elif file.startswith(f"{hardware.FOLDER}/"):
        found += hardware.linked(root, place, setting)
    if kind == GUESS and setting.get("status") == "settled" and "test" not in setting:
        found.append("a guess is settled only by a `test` that shows that it works")
    if "test" in setting and not decisions.is_test(root, str(setting["test"])):
        found.append(f"there is no test `{setting['test']}`")
    if "decision" in setting and setting["decision"] not in known:
        found.append(f"there is no decision {setting['decision']}")
    texts = " ".join(str(setting.get(key, "")) for key in LIMITS)
    mentioned = set(decisions.MENTION.findall(texts))
    return found + [f"there is no decision {number}" for number in sorted(mentioned - known)]


def complete(book: Fields, code: dict[str, Described]) -> Fields:
    """Copy each meaning from the code, and put the fields in order."""

    def ordered(value: object, name: str) -> object:
        if not isinstance(value, dict):
            return value
        fields = cast("Fields", value)
        if is_group(fields):
            return {key: ordered(inner, f"{name}.{key}") for key, inner in fields.items()}
        if (said := code.get(name.removeprefix("."))) and said.meaning:
            fields = {**fields, "meaning": said.meaning}
        first = [key for key in FIELDS if key in fields]
        return {key: fields[key] for key in dict.fromkeys([*first, *fields])}

    return cast("Fields", ordered(book, "")) if book else book


def layout(book: Mapping[str, object]) -> str:
    """Write a book the way every book is laid out."""
    return json.dumps(book, indent=2, ensure_ascii=False) + "\n"


def line_of(text: str, name: str) -> int:
    """Find the line of a setting. Its groups and its own name stand there one after another."""
    lines, at = text.splitlines(), 0
    for depth, part in enumerate(name.split("."), 1):
        start = f"{'  ' * depth}{json.dumps(part, ensure_ascii=False)}:"
        at = next((n for n in range(at, len(lines)) if lines[n].startswith(start)), at)
    return at + 1


def check_book(root: Path, book: str, known: set[str]) -> list[Finding]:
    """Check one book."""
    path = path_of(book)
    text = (root / path).read_text(encoding="utf-8")
    try:
        content = read(text)
    except ValueError as error:
        return [Finding(path, 1, "READ", f"cannot be read: {error}")]
    there = settings(content)
    code = expected(root, book, there)
    found: list[Finding] = []
    if text != layout(complete(content, {})):
        found.append(Finding(path, 1, "READ", "run `uv run tools/fix.py` to lay it out"))
    missing = [name for name in code if name not in there]
    unknown = "the code has no such setting"
    if book == fixed_book.NAME:
        unknown = f"{fixed_book.REQUIRED} has no such value"
    found += [Finding(path, 1, "RECORD", f"{name}: this setting is missing") for name in missing]
    for name, setting in there.items():
        said = code.get(name)
        problems: list[tuple[str, list[str]]]
        if said is None:
            problems = [("RECORD", [unknown])]
        elif not isinstance(setting, dict):
            problems = [("SHAPE", ["a setting has fields, such as `value` and `unit`"])]
        else:
            fields = cast("Fields", setting)
            is_told = book != fixed_book.NAME  # the docstring tells the meaning
            stale = is_told and fields.get("meaning") != said.meaning
            problems = [
                (
                    "RECORD",
                    ["the docstring does not say what it means"] * (is_told and not said.meaning),
                ),
                ("RECORD", ["run `uv run tools/fix.py` to copy its meaning"] * stale),
                ("SHAPE", shape(fields)),
                ("LONG", lengths(fields)),
                ("VALUE", values(f"{book}.{name}", fields, said.kind)),
                ("SOURCE", sources(root, fields, known)),
                ("SOURCE", unmeasured(f"{book}.{name}", fields)),
            ]
        line = line_of(text, name)
        found += [
            Finding(path, line, rule, f"{name}: {p}") for rule, said in problems for p in said
        ]
    return found


def fixed_module(root: Path) -> str:
    """Write the module that the fixed book gives. The book has to be free of findings."""
    there = settings(read((root / fixed_book.BOOK).read_text(encoding="utf-8")))
    entries = {name: cast("Fields", setting) for name, setting in there.items()}
    known = {name: one["value"] for name, one in entries.items() if one["status"] != "open"}
    return fixed_book.module(known, fixed_book.required(root))


def check_fixed(root: Path, known: set[str]) -> list[Finding]:
    """Check the fixed book and the module made from it."""
    path = fixed_book.BOOK
    if found := check_book(root, fixed_book.NAME, known):
        return found
    text = (root / path).read_text(encoding="utf-8")
    uploaded = {fixed_book.constant(name) for name in in_code(root, "flight")}
    names = list(settings(read(text)))
    constants = [fixed_book.constant(name) for name in names]
    for name, own in zip(names, constants, strict=True):
        if constants.count(own) > 1:
            said = f"{name}: another group has this name too"
            found.append(Finding(path, line_of(text, name), "FIXED", said))
        if own in uploaded:
            said = f"{name}: a settings card has this name too, so give one of them another"
            found.append(Finding(path, line_of(text, name), "FIXED", said))
    module = root / fixed_book.MODULE
    made = module.read_text(encoding="utf-8") if module.is_file() else ""
    if not found and made != fixed_module(root):
        said = f"run `uv run tools/fix.py` to make it from {path}"
        found.append(Finding(fixed_book.MODULE, 1, "FIXED", said))
    return found


def check(root: Path) -> list[Finding]:
    """Check everything in config/."""
    known = decisions.numbers_in(root)
    found: list[Finding] = []
    books = {path_of(book): book for book in RECORDS}
    for path in sorted((root / FOLDER).iterdir()):
        name = path.relative_to(root).as_posix()
        if name in books:
            found += check_book(root, books[name], known)
        elif name == fixed_book.BOOK:
            found += check_fixed(root, known)
        else:
            said = f"only {', '.join([*books, fixed_book.BOOK])} belong here"
            found.append(Finding(name, 1, "READ", said))
    found += [
        Finding(f"{CONFIG}/{path.name}", 1, "READ", "config/ holds only books/ and cards/")
        for path in (root / CONFIG).iterdir()
        if path.name not in BESIDE
    ]
    if (root / fixed_book.MODULE).is_file() and not (root / fixed_book.BOOK).is_file():
        said = f"the book of these values, {fixed_book.BOOK}, is missing"
        found.append(Finding(fixed_book.MODULE, 1, "FIXED", said))
    return sorted(set(found))


def write(root: Path) -> None:
    """Copy the meanings into every book, lay it out, and make the module of fixed values.

    What cannot be read stays as it is, and so does the module while the fixed book has findings.
    """
    for book in (*RECORDS, fixed_book.NAME):
        path = root / path_of(book)
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        try:
            content = read(text)
            better = layout(complete(content, expected(root, book, settings(content))))
        except (ValueError, SyntaxError):
            continue  # the check says why
        if better != text:
            path.write_text(better, encoding="utf-8", newline="\n")
    if not (root / fixed_book.BOOK).is_file():
        return
    found = check_fixed(root, decisions.numbers_in(root))
    if [finding.path for finding in found] == [fixed_book.MODULE]:
        made = fixed_module(root)
        (root / fixed_book.MODULE).write_text(made, encoding="utf-8", newline="\n")


def main(arguments: list[str]) -> int:
    """Write the books or print every finding, and return the exit code."""
    places = [argument for argument in arguments if argument != "--write"]
    root = Path(places[0] if places else ".").resolve()
    if "--write" in arguments:
        write(root)
        return 0
    if not (root / CONFIG).exists():
        print("there are no settings books yet")
        return 0
    if missing := [path_of(book) for book in RECORDS if not (root / path_of(book)).is_file()]:
        print(f"missing: {', '.join(missing)}")
        return 2
    found = check(root)
    for finding in found:
        print(finding)
    print(f"{len(found)} problems")
    if not found and not (root / fixed_book.BOOK).is_file():
        print(f"note: there is no {fixed_book.BOOK} yet")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
