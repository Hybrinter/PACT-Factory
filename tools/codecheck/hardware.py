"""Keep the records in hardware/ complete, short and true to the code.

    python tools/codecheck/hardware.py [ROOT]

`payload.toml` says what our hardware is, `carrier.toml` what Aegis's pallet carrier offers, allows
and demands, and `facility.toml` what the facility does. A part is a table, and each fact about it
is a table below it. A fact takes the `status`, `source` and `date` of its part unless it states its
own.

READ     All three files are TOML, no other file is there, and no line is longer than 100
         characters.
SHAPE    Each part and each fact has the fields that its status needs, and no unknown ones.
LONG     No text is longer than its limit. If one is, keep what matters most.
VALUE    A fact has one value or a range, with a known unit. One that is open or withheld has none.
SOURCE   The source says what kind it is and where to find it. Files and decisions named here exist.
CODE     A constant that a fact names in `code` is written there as the same number.
LIMIT    A payload fact that names a carrier or facility limit in `within` (as
         `hardware/carrier.toml#section.fact` or `hardware/facility.toml#section.fact`) keeps to it,
         or names in `conflict` an open decision about that. `within` is for what we must not
         exceed, never for what a part must survive. A `conflict` that is over has to go.
RETIRED  The model names that a part retired are used nowhere else, except in old documents.

It cannot tell whether a value is right, or whether a source really says so. Settings that name a
fact as their source are compared by books.py. The exit code is 0 when nothing was found, 1 when
something was, and 2 when one of the files is missing.
"""

from __future__ import annotations

import ast
import datetime as dt
import math
import re
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, cast

# `python -P` leaves out this file's own directory, so that nothing there can hide a library.
sys.path.append(str(Path(__file__).resolve().parents[1]))

from codecheck import decisions, files
from codecheck.rules import Finding

if TYPE_CHECKING:
    from collections.abc import Iterator

FOLDER = "hardware"
PAYLOAD = "hardware/payload.toml"
CARRIER = "hardware/carrier.toml"
FACILITY = "hardware/facility.toml"
RECORDS = (PAYLOAD, CARRIER, FACILITY)
LIMIT_RECORDS = (CARRIER, FACILITY)
LINE = 100
STATUSES = ("open", "provisional", "settled")  # from the least certain to the most
INHERITED = ("status", "source", "date")
GUESS = "assumed"
KINDS = ("owner", "aegis", "measured", "datasheet", "document", "computed", GUESS)
# Who takes part in a test: with the real stage and cameras, or only with a Jetson (DAT-014).
LEVELS = {"hil", "pil"}
# The most characters in each text, counted without the line breaks.
LIMITS = {"what": 140, "source": 120, "reason": 240, "revisit": 140, "question": 240, "why": 140}
MOST_OTHERS = 3
SHARED = {*INHERITED, "reason", "revisit", "question"}
OF_A_PART = SHARED | {"what", "model", "serial", "revision", "on_hand", "in_tests", "retired"}
AMOUNTS = {"value", "min", "max"}
REVEALING = AMOUNTS | {"rated", "other", "code", "within", "conflict"}
OF_A_FACT = SHARED | REVEALING | {"unit", "withheld"}
TEXTS = ("what", "model", "revision", "source", "reason", "revisit", "question", "conflict")
LISTS = ("in_tests", "retired", "code")
NO_UNIT = "none"
UNITS = {
    *(NO_UNIT, "count", "px", "byte", "bit/s", "baud", "electron"),
    *("s", "ms", "h/week", "Hz", "um", "mm", "nm", "deg", "deg/s"),
    *("g", "Grms", "kg", "kg*mm2", "N", "Nm", "mNm", "V", "A", "W", "degC"),
}
NAME = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")
# Old documents keep the names of their time.
KEPT = ("hardware/", "docs/decisions/", "specs/", "config/cards/", "uv.lock")

type Fields = dict[str, object]
type Record = dict[str, Fields]


def is_number(value: object) -> bool:
    """Tell whether a value is a finite number. Python takes `true` for one."""
    return type(value) in {int, float} and math.isfinite(cast("float", value))


def read(text: str) -> Record:
    """Read a record, or raise `ValueError` if it is not one."""
    found = tomllib.loads(text)
    if stray := [name for name, part in found.items() if not isinstance(part, dict)]:
        raise ValueError(f"`{stray[0]}` belongs to no part")
    return cast("Record", found)


def readable(text: str) -> Record:
    """Read a record, or nothing if it cannot be read."""
    try:
        return read(text)
    except ValueError:
        return {}


def own(part: Fields) -> Fields:
    """Read what a part says about itself, without its facts."""
    return {key: value for key, value in part.items() if not isinstance(value, dict)}


def entries(record: Record) -> dict[str, Fields]:
    """List every part as `stage` and every fact as `stage.torque`, each with its own fields."""
    found: dict[str, Fields] = {}
    for name, part in record.items():
        found[name] = own(part)
        facts = {key: value for key, value in part.items() if isinstance(value, dict)}
        found |= {f"{name}.{key}": cast("Fields", fact) for key, fact in facts.items()}
    return found


def whole(record: Record, name: str) -> Fields:
    """Read an entry together with what it takes from its part."""
    found = entries(record)
    part = found.get(name.partition(".")[0], {})
    return {key: part[key] for key in INHERITED if key in part} | found.get(name, {})


def words(value: object) -> str:
    """Join the lines of a text."""
    return " ".join(str(value).split())


def fields_of_a_part(part: Fields) -> Iterator[str]:
    """Say what is wrong with the fields that only a part has."""
    yield from (f"a part needs `{key}`" for key in ("what", *INHERITED) if key not in part)
    count = part.get("on_hand", 0)
    if type(count) is not int or count < 0:
        yield "`on_hand` has to be how many we have"
    if set(decisions.listed(part, "in_tests")) - LEVELS:
        yield f"`in_tests` lists only {' and '.join(sorted(LEVELS))}"
    serial = part.get("serial", "x")
    if not (isinstance(serial, str) and serial.strip()) and not decisions.is_list_of_names(serial):
        yield "`serial` has to be text, or a list if we have several"


def shape(name: str, entry: Fields, about: Fields) -> Iterator[str]:
    """Say which fields are missing, unknown or of the wrong kind."""
    status = about.get("status")
    is_part = "." not in name
    if not NAME.fullmatch(name.rpartition(".")[2]):
        yield "write the name in lower case, with underscores"
    unknown = sorted(entry.keys() - (OF_A_PART if is_part else OF_A_FACT))
    yield from (f"`{key}` is not a field of a {'part' if is_part else 'fact'}" for key in unknown)
    if status not in STATUSES:
        yield f"`status` has to be one of {', '.join(STATUSES)}"
    if status == "settled" and str(about.get("source")).startswith(GUESS):
        yield "a guess cannot be settled"
    if "withheld" in entry:
        if entry["withheld"] is not True:
            yield "`withheld` can only be true"
        if "reason" not in entry:
            yield "what is withheld needs a `reason` that says where to ask"
    elif status == "provisional" and "revisit" not in entry:
        yield "what is provisional needs `revisit`"
    elif (status == "open") != ("question" in entry):
        yield "what is open needs a `question`, and nothing else has one"
    yield from (
        f"`{key}` has to be text"
        for key in TEXTS
        if key in entry and not (isinstance(entry[key], str) and str(entry[key]).strip())
    )
    yield from (
        f"`{key}` has to be a list of names"
        for key in LISTS
        if not decisions.is_list_of_names(entry.get(key, []))
    )
    if "date" in entry and type(entry["date"]) is not dt.date:
        yield "write `date` as 2026-12-31, without quotes"
    if is_part:
        yield from fields_of_a_part(entry)


def others(entry: Fields) -> list[Fields]:
    """Read the values that lost against the one in force."""
    listed = entry.get("other", [])
    found = cast("list[object]", listed) if isinstance(listed, list) else [listed]
    return [cast("Fields", one) if isinstance(one, dict) else {} for one in found]


def lengths(entry: Fields) -> Iterator[str]:
    """Say which texts are too long."""
    for texts in (entry, *others(entry)):
        for key, limit in LIMITS.items():
            if (size := len(words(texts.get(key, "")))) > limit:
                yield f"`{key}` has {size} characters; {limit} are allowed"


def values(entry: Fields, status: object) -> Iterator[str]:
    """Say what is wrong with the value of a fact, its unit and the values that lost."""
    if entry.get("withheld"):
        if shown := sorted(entry.keys() & REVEALING):
            yield f"what is withheld has no `{shown[0]}`"
        return
    given = entry.keys() & AMOUNTS
    if status == "open" and given:
        yield "what is open has no value; a guess is provisional"
    if status != "open" and given not in ({"value"}, {"min", "max"}):
        yield "a fact has either `value`, or `min` and `max`"
    numeric = [key for key in ("min", "max", "rated") if key in entry]
    yield from (f"`{key}` has to be a number" for key in numeric if not is_number(entry[key]))
    low, high = entry.get("min"), entry.get("max")
    if is_number(low) and is_number(high) and cast("float", low) > cast("float", high):
        yield "`min` is above `max`"
    value, unit = entry.get("value"), entry.get("unit")
    if "value" in entry and not (is_number(value) or isinstance(value, bool | str)):
        yield "`value` has to be a finite number, a text, or true or false"
    if (given and unit is None) or (unit is not None and unit not in UNITS):
        yield f"`unit` has to be one of {', '.join(sorted(UNITS))}"
    elif isinstance(value, bool | str) and unit != NO_UNIT:
        yield f"only a number has a unit; write `{NO_UNIT}`"
    lost = others(entry)
    if len(lost) > MOST_OTHERS or any(one.keys() != {"value", "source", "why"} for one in lost):
        yield f"`other` holds at most {MOST_OTHERS} entries, each with `value`, `source` and `why`"


def sources(root: Path, entry: Fields, known: set[str]) -> Iterator[str]:
    """Say what is wrong with the sources, and which files and decisions do not exist."""
    for said in (one["source"] for one in (entry, *others(entry)) if "source" in one):
        kind, _, place = (part.strip() for part in str(said).partition(":"))
        if kind not in KINDS:
            yield f"`source` has to start with one of {', '.join(KINDS)}, then a colon"
        elif not place and kind != GUESS:
            yield "`source` has to say where to find it, after a colon"
        file = place.split("#")[0].split(" ")[0].rstrip(",")
        if "/" in file and "://" not in file and not (root / file).is_file():
            yield f"there is no file `{file}`"
    mentioned = set(decisions.MENTION.findall(" ".join(str(value) for value in entry.values())))
    yield from (f"there is no decision {number}" for number in sorted(mentioned - known))


def literal(root: Path, name: str) -> object:
    """Read a constant of our code without running it, or nothing if it is not a plain number."""
    module, _, constant = name.rpartition(".")
    for source in sorted(root.glob("packages/*/src")):
        path = source.joinpath(*module.split(".")).with_suffix(".py")
        if not path.is_file():
            continue
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if constant in decisions.named(node) and isinstance(node, ast.Assign | ast.AnnAssign):
                value = node.value.value if isinstance(node.value, ast.Constant) else None
                return value if is_number(value) else None
    return None


def copies(root: Path, entry: Fields) -> Iterator[str]:
    """Say which constants in the code differ from the fact."""
    for name in decisions.listed(entry, "code"):
        there = literal(root, name)
        if there is None:
            yield f"`{name}` is no plain number at the top level of a module"
        elif there != entry.get("value"):
            yield f"`{name}` is {there}, but this says {entry.get('value')}"


def is_beyond(entry: Fields, limit: Fields) -> bool:
    """Tell whether a value or range leaves what the carrier or facility allows.

    A single limit is the most. Raises `ValueError` if the two cannot be compared.
    """
    low, high = (entry.get(key, entry.get("value")) for key in ("min", "max"))
    has_min = "min" in limit
    least, most = limit.get("min", -math.inf), limit.get("max", limit.get("value"))
    if not (is_number(low) and is_number(high) and is_number(most)) or (
        has_min and not is_number(least)
    ):
        raise ValueError("only numbers can be compared")
    if has_min and cast("float", least) > cast("float", most):
        raise ValueError("the limit has `min` above `max`")
    if entry.get("unit") != limit.get("unit"):
        raise ValueError(f"the limit is in `{limit.get('unit')}`")
    bounds = [cast("float", number) for number in (least, low, high, most)]
    return bounds != sorted(bounds)


def limits(
    path: str, entry: Fields, allowed: dict[str, Fields], undecided: set[str]
) -> Iterator[str]:
    """Say if a fact exceeds its limit without a conflict, or has a conflict without need."""
    if path != PAYLOAD:
        if "within" in entry or "conflict" in entry:
            yield f"`within` and `conflict` belong only in {PAYLOAD}"
        return
    conflict = entry.get("conflict")
    if "within" not in entry:
        yield from ["`conflict` needs the limit in `within`"] * (conflict is not None)
        return
    name = str(entry["within"])
    if name not in allowed:
        sources = " or ".join(LIMIT_RECORDS)
        yield f"`within` has to name a fact of {sources}, as `path#section.fact`"
        return
    try:
        beyond = is_beyond(entry, allowed[name])
    except ValueError as error:
        yield f"`within` cannot use `{name}`: {error}"
        return
    if beyond and conflict is None:
        yield f"this exceeds `{name}`; change it, or name an open decision"
    elif beyond and not (isinstance(conflict, str) and conflict in undecided):
        yield f"{conflict} is not open, so this has to keep to `{name}`"
    elif conflict is not None and not beyond:
        yield f"this keeps to `{name}`, so remove `conflict`"


def conflicts(record: Record) -> list[str]:
    """List what exceeds a carrier or facility limit for now, with the decision about it."""
    return [
        f"{name} exceeds {entry.get('within')}: {entry['conflict']}"
        for name, entry in entries(record).items()
        if "conflict" in entry
    ]


def certainty(entry: Fields) -> int:
    """Rank how certain an entry is; one without a proper status is the least certain."""
    status = entry.get("status")
    return STATUSES.index(status) if isinstance(status, str) and status in STATUSES else 0


def linked(root: Path, place: str, setting: Fields) -> list[str]:
    """Say how a setting differs from the fact that it names, as `hardware/payload.toml#a.b`."""
    path, _, name = place.partition("#")
    if path not in RECORDS or not (root / path).is_file():
        return [f"there is no record `{path}`"]
    try:
        record = read((root / path).read_text(encoding="utf-8"))
    except ValueError:
        return [f"`{path}` cannot be read"]
    if "." not in name or name not in entries(record):
        return [f"`{path}` has no fact `{name}`"]
    fact = whole(record, name)
    if "value" not in fact:
        return [f"`{name}` of `{path}` has no single value"]
    found: list[str] = []
    if repr(setting.get("value")) != repr(fact["value"]) or setting.get("unit") != fact.get("unit"):
        found.append(f"`{path}` says {fact['value']} {fact.get('unit')} for `{name}`")
    part = record[name.partition(".")[0]]
    if certainty(setting) > min(certainty(fact), certainty(part)):
        found.append(f"this cannot be more certain than `{name}` of `{path}`")
    return found


def undecided(root: Path) -> set[str]:
    """List the decisions that are still open."""
    paths = sorted((root / decisions.FOLDER).glob("*.toml"))
    every = [tomllib.loads(path.read_text(encoding="utf-8")) for path in paths]
    return {key for found in every for key, one in found.items() if one.get("status") == "open"}


def retired(root: Path, record: Record) -> Iterator[Finding]:
    """Find the old model names in every other file."""
    names = {
        old: name for name, part in record.items() for old in decisions.listed(part, "retired")
    }
    patterns = {
        old: re.compile(rf"(?<![\w-]){re.escape(old)}(?![\w])", re.IGNORECASE) for old in names
    }
    for path in files.tracked(root):
        text = "" if path.startswith(KEPT) else files.read(root / path) or ""
        for old, pattern in patterns.items():
            message = f"`{old}` is retired; {PAYLOAD} says what `{names[old]}` is"
            for hit in pattern.finditer(text):
                yield Finding(path, text.count("\n", 0, hit.start()) + 1, "RETIRED", message)


def check(root: Path) -> list[Finding]:
    """Check everything in hardware/."""
    known, still_open = decisions.numbers_in(root), undecided(root)
    found: list[Finding] = []
    records: dict[str, Record] = {}
    for path in sorted((root / FOLDER).iterdir()):
        name = path.relative_to(root).as_posix()
        if name not in RECORDS:
            message = f"only {', '.join(RECORDS[:-1])} and {RECORDS[-1]} belong here"
            found.append(Finding(name, 1, "READ", message))
            continue
        try:
            records[name] = read(path.read_text(encoding="utf-8"))
        except ValueError as error:
            found.append(Finding(name, 1, "READ", f"cannot be read: {error}"))
    allowed = {
        f"{source}#{fact}": entry
        for source in LIMIT_RECORDS
        for fact, entry in entries(records.get(source, {})).items()
        if "." in fact
    }
    for path, record in records.items():
        lines = (root / path).read_text(encoding="utf-8").splitlines()
        found += [
            Finding(path, number, "READ", f"the line is longer than {LINE} characters")
            for number, line in enumerate(lines, 1)
            if len(line) > LINE
        ]
        for name, entry in entries(record).items():
            about, is_fact = whole(record, name), "." in name
            problems = {
                "SHAPE": [*shape(name, entry, about)],
                "LONG": [*lengths(entry)],
                "VALUE": [*values(entry, about.get("status"))] if is_fact else [],
                "SOURCE": [*sources(root, entry, known)],
                "CODE": [*copies(root, entry)],
                "LIMIT": [*limits(path, entry, allowed, still_open)],
            }
            line = next((n for n, text in enumerate(lines, 1) if text.startswith(f"[{name}]")), 1)
            found += [
                Finding(path, line, rule, f"{name}: {said}")
                for rule, saying in problems.items()
                for said in saying
            ]
    return sorted({*found, *retired(root, records.get(PAYLOAD, {}))})


def main(arguments: list[str]) -> int:
    """Print every finding and every open conflict, and return the exit code."""
    root = Path(arguments[0] if arguments else ".").resolve()
    if missing := [path for path in RECORDS if not (root / path).is_file()]:
        print(f"missing: {', '.join(missing)}")
        return 2
    found = check(root)
    for finding in found:
        print(finding)
    print(f"{len(found)} problems")
    if not found:
        record = read((root / PAYLOAD).read_text(encoding="utf-8"))
        for said in conflicts(record):
            print(f"note: {said}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
