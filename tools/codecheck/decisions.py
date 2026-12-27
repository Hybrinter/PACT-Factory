"""Keep the decisions in docs/decisions/ short, complete and true to the code.

    python tools/codecheck/decisions.py [ROOT]

SHAPE  Every decision has the fields that its status needs, and no others.
LONG   No field is longer than its limit, and no line is longer than 100 characters. If one does
       not fit, keep what matters most, or split the decision. Do not move the rest elsewhere.
LINK   The code, tests, settings and decisions that a decision names exist. A setting is named by
       its file in config/ and its place there, such as `flight.tracking.exit_angle_deg`.

It cannot tell whether a decision is right, or whether the code follows it. The exit code is 0
when nothing was found, 1 when something was, and 2 when an area has no decisions.
"""

from __future__ import annotations

import ast
import datetime as dt
import re
import sys
import tomllib
from pathlib import Path
from typing import cast

# `python -P` leaves out this file's own directory, so that nothing there can hide a library.
sys.path.append(str(Path(__file__).resolve().parents[1]))

from codecheck.rules import Finding

FOLDER = "docs/decisions"
AREAS = {
    "data": "DAT",
    "hardware": "HAR",
    "safety": "SAF",
    "simulator": "SIM",
    "tracking": "TRK",
}
LINE = 100
# The most characters in each text, counted without the line breaks.
LIMITS = {"title": 72, "decision": 320, "question": 240, "why": 240, "revisit": 140}
LISTS = ("code", "settings", "tests")
VALUES = "config"
NEEDED = {
    "settled": {"title", "status", "date", "decision", "why"},
    "provisional": {"title", "status", "date", "decision", "why", "revisit"},
    "open": {"title", "status", "date", "question"},
}
ALLOWED = {
    "settled": {"revisit", *LISTS},
    "provisional": set(LISTS),
    "open": {"why", *LISTS},
}
MENTION = re.compile(rf"\b(?:{'|'.join(AREAS.values())})-\d+\b")

type Decision = dict[str, object]


def is_list_of_names(value: object) -> bool:
    """Tell whether a value is a list that holds only text."""
    return isinstance(value, list) and all(
        isinstance(name, str) for name in cast("list[object]", value)
    )


def shape(decision: Decision) -> list[str]:
    """Say which fields are missing, unknown or of the wrong kind."""
    status = decision.get("status")
    if status not in NEEDED:
        return [f"`status` has to be one of {', '.join(NEEDED)}"]
    status = str(status)
    missing = NEEDED[status] - decision.keys()
    extra = decision.keys() - NEEDED[status] - ALLOWED[status]
    found = [f"a decision that is {status} needs `{key}`" for key in sorted(missing)]
    found += [f"a decision that is {status} has no `{key}`" for key in sorted(extra)]
    found += [
        f"`{key}` has to be text"
        for key in LIMITS
        if key in decision and not (isinstance(decision[key], str) and str(decision[key]).strip())
    ]
    found += [
        f"`{key}` has to be a list of names"
        for key in LISTS
        if not is_list_of_names(decision.get(key, []))
    ]
    if type(decision.get("date")) is not dt.date:
        found.append("write `date` as 2026-12-31, without quotes")
    return found


def lengths(decision: Decision) -> list[str]:
    """Say which texts are too long."""
    sizes = {key: len(" ".join(str(decision.get(key, "")).split())) for key in LIMITS}
    return [
        f"`{key}` has {size} characters; {LIMITS[key]} are allowed"
        for key, size in sizes.items()
        if size > LIMITS[key]
    ]


def listed(decision: Decision, key: str) -> list[str]:
    """Read a list of names."""
    names = decision.get(key, [])
    return [str(name) for name in cast("list[object]", names)] if isinstance(names, list) else []


def named(node: ast.stmt) -> set[str]:
    """List the names that a statement defines."""
    match node:
        case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
            return {node.name}
        case ast.Assign():
            return {target.id for target in node.targets if isinstance(target, ast.Name)}
        case ast.AnnAssign(target=ast.Name(id=name)):
            return {name}
        case _:
            return set()


def defines(path: Path, name: str) -> bool:
    """Tell whether a Python file defines a name, such as `limit` or `Gimbal.move`."""
    body: list[ast.stmt] = ast.parse(path.read_text(encoding="utf-8")).body
    for part in name.split("."):
        node = next((node for node in body if part in named(node)), None)
        if node is None:
            return False
        body = node.body if isinstance(node, ast.ClassDef) else []
    return True


def is_code(root: Path, name: str) -> bool:
    """Tell whether a dotted name is a module of ours or something that one defines."""
    parts = name.split(".")
    for size in range(len(parts), 1, -1):
        for source in root.glob("packages/*/src"):
            module = source.joinpath(*parts[:size])
            for path in (module.with_suffix(".py"), module / "__init__.py"):
                if path.is_file():
                    return size == len(parts) or defines(path, ".".join(parts[size:]))
    return False


def is_test(root: Path, name: str) -> bool:
    """Tell whether a test exists, written as pytest does: path/to/test_file.py::test_name."""
    path, _, function = name.partition("::")
    file = root / path
    return file.is_file() and (not function or defines(file, function.replace("::", ".")))


def is_setting(root: Path, name: str) -> bool:
    """Tell whether a file in config/ holds a value under this name."""
    file, *parts = name.split(".")
    path = root / VALUES / f"{file}.toml"
    value: object = tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
    for part in parts:
        value = cast("dict[str, object]", value).get(part) if isinstance(value, dict) else None
    return value is not None and not isinstance(value, dict)


def links(root: Path, decision: Decision, known: set[str]) -> list[str]:
    """Say which code, tests, settings and decisions do not exist."""
    found = [f"there is no code `{n}`" for n in listed(decision, "code") if not is_code(root, n)]
    found += [f"there is no test `{n}`" for n in listed(decision, "tests") if not is_test(root, n)]
    settings = listed(decision, "settings")
    found += [f"there is no setting `{n}`" for n in settings if not is_setting(root, n)]
    text = " ".join(str(decision.get(key, "")) for key in LIMITS)
    return found + [f"there is no decision {n}" for n in sorted(set(MENTION.findall(text)) - known)]


def numbers(area: str, keys: list[str]) -> list[str]:
    """Say which numbers do not fit the area or are out of order."""
    prefix = AREAS[area]
    bad = [key for key in keys if not re.fullmatch(rf"{prefix}-\d{{3}}", key)]
    found = [f"[{key}] write the number as {prefix}-001" for key in bad]
    return found or ([] if keys == sorted(keys) else ["put the decisions in order of number"])


def check(root: Path) -> list[Finding]:
    """Check every file of decisions."""
    found: list[Finding] = []
    areas: dict[str, tuple[str, dict[str, Decision]]] = {}
    for path in sorted((root / FOLDER).iterdir()):
        name = path.relative_to(root).as_posix()
        if path.suffix != ".toml" or path.stem not in AREAS:
            message = f"only {', '.join(f'{area}.toml' for area in AREAS)} belong here"
            found.append(Finding(name, 1, "SHAPE", message))
            continue
        text = path.read_text(encoding="utf-8")
        areas[name] = (text, cast("dict[str, Decision]", tomllib.loads(text)))
    known = {key for _, decisions in areas.values() for key in decisions}
    for name, (text, decisions) in areas.items():
        lines = text.splitlines()
        found += [
            Finding(name, number, "LONG", f"the line is longer than {LINE} characters")
            for number, line in enumerate(lines, 1)
            if len(line) > LINE
        ]
        order = numbers(Path(name).stem, list(decisions))
        found += [Finding(name, 1, "SHAPE", problem) for problem in order]
        for key, decision in decisions.items():
            line = next((n for n, text in enumerate(lines, 1) if text.startswith(f"[{key}]")), 1)
            for rule, problems in (
                ("SHAPE", shape(decision)),
                ("LONG", lengths(decision)),
                ("LINK", links(root, decision, known)),
            ):
                found += [Finding(name, line, rule, f"{key}: {text}") for text in problems]
    return sorted(set(found))


def main(arguments: list[str]) -> int:
    """Print every finding and return the exit code."""
    root = Path(arguments[0] if arguments else ".").resolve()
    try:
        for area in AREAS:
            path = root / FOLDER / f"{area}.toml"
            if not path.is_file() or not tomllib.loads(path.read_text(encoding="utf-8")):
                print(f"{FOLDER}/{area}.toml is missing or empty")
                return 2
        found = check(root)
    except tomllib.TOMLDecodeError as error:
        print(f"a file in {FOLDER} cannot be read: {error}")
        return 1
    for finding in found:
        print(finding)
    print(f"{len(found)} problems")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
