"""Find every protected change of a branch, so that only the owner can accept one.

    python tools/codecheck/guard.py                 The working tree against origin/main, or the
                                                    release branch from which the work began.
    python tools/codecheck/guard.py --report        Report needed labels as notes and fail only on
                                                    hard refusals or comparison errors.
    python tools/codecheck/guard.py BASE HEAD       One commit against another.

Each change belongs to one of nine guards, and each guard has a label of its own. The owner can so
accept a decision and send back a change to a check that came with it. A change that fits no other
guard belongs to `checker-guard`. In CI, accept.py runs this and reads the labels.

It reads both versions as text and never runs them, so CI can run the version on the target branch
against a pull request that changes the guard itself. It does not judge whether a change makes a
check weaker or stricter: a new checker can switch off the others as easily as an edited one. So it
reports every change to the checks, to the tools and settings they use, and to the instructions for
agents, and every file that the checks would not read. Ordinary code, tests, documents and
libraries are not reported.

No label accepts a flight card that is not ready. flight_ready.py says which one is not, and why.

The exit code is 0 when nothing protected changed, 1 when something did or a card is not ready, and
2 when the two versions could not be compared.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import os
import re
import shlex
import subprocess
import sys
import tempfile
import tomllib
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, cast

# `python -P` leaves out this file's own directory, so that nothing there can hide a library.
sys.path.append(str(Path(__file__).resolve().parents[1]))

import yaml

from codecheck import books, flight_ready, hardware
from codecheck.files import without_strings
from codecheck.scope import is_any, nearest

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

CONTRACT = ".factory/repo.yaml"  # legacy fallback for older branches and release/0.0
POLICY = "pyproject.toml"
LOCK = "uv.lock"
WORKFLOWS = (".github/workflows/*.yml", ".github/workflows/*.yaml")
DECISIONS = ("docs/decisions/*.toml",)
WORDS = "docs/vocabulary.toml"
SPELLING = "docs/spelling.txt"
UNITS = ("packages/*/src/**/units.py",)
BOOKS = ("config/*.json",)
FLOWN = ("cards/**",)
RECORDED = ("hardware/**",)
# Every change in tests/acceptance/ — new, edited or removed — requires the owner's acceptance.
APPROVED = ("tests/acceptance/**",)
# These decide whether a card is ready to fly, together with tools/flight/.
JUDGING = (
    "packages/common/src/pact/common/software.py",
    *(
        f"packages/ground/src/pact/ground/{name}.py"
        for name in ("checkout", "evidence", "readiness", "software")
    ),
)
# The values, and the code that says what each means, in which range it may lie and how it is read.
CONFIGURED = (
    "config/**",
    "packages/common/src/pact/common/contracts/configuration.py",
    "packages/common/src/pact/common/settings_file.py",
)
WATCHED = (  # any change is reported, new files included
    "tools/**",
    ".github/**",
    ".githooks/**",
    ".claude/**",
    "**/CODEOWNERS",
    "**/AGENTS.md",
    "**/CLAUDE.md",
    ".python-version",
    "**/.gitattributes",
    *UNITS,
    *CONFIGURED,
    *FLOWN,
    *JUDGING,
    *RECORDED,
    *APPROVED,
    WORDS,
    SPELLING,
    "docs/decisions/**",
)
# A number with a name in this code belongs in config/, unless it protects hardware or people.
SHIPPED = tuple(
    f"packages/{name}/src/**/*.py" for name in ("common", "flight", "ground", "training")
)
# The checks read Python here and nowhere else.
CODE = ("packages/*/src/pact/**", "packages/*/tests/**", "tests/**", "tools/**")
# Code to ship, in a directory whose name makes ruff, `rules` and coverage take it for a test.
POSING = ("packages/*/src/**/tests/**",)
# Python can run these, or prefer them to a .py file, but no check reads them.
UNREADABLE = {".ipynb", ".pth", ".pyc", ".pyd", ".pyi", ".pyo", ".pyw", ".pyx", ".so"}
# Files that override pyproject.toml, or change which tests run.
OVERRIDES = {
    "conftest.py",
    "pytest.ini",
    ".pytest.ini",
    "pytest.toml",
    ".pytest.toml",
    "tox.ini",
    "setup.cfg",
    "ruff.toml",
    ".ruff.toml",
    "pyrefly.toml",
    ".pyrefly.toml",
    ".importlinter",
    ".coveragerc",
    ".coveragerc.toml",
    ".codespellrc",
    "uv.toml",
}

type Key = tuple[str, ...]
type Files = Mapping[str, str]


@dataclass(frozen=True)
class Guard:
    """One kind of protected change, with the label that accepts it."""

    name: str
    label: str
    subject: str
    note: str = ""


CHECKER = Guard("checker-guard", "checker-change", "Checks")
DECISION = Guard("decision-guard", "decision-change", "Decisions")
VOCABULARY = Guard(
    "vocabulary-guard",
    "vocabulary-change",
    "Vocabulary",
    "The check `vocabulary` allows a name again once it is no longer retired.",
)
UNIT = Guard(
    "unit-guard",
    "unit-change",
    "Units",
    "The check `specs` relies on these types, and does not check this file for bare numbers.",
)
ACCEPTANCE = Guard("acceptance-guard", "acceptance-change", "Approved tests")
CONFIG = Guard(
    "config-guard",
    "config-change",
    "Settings",
    "Merging this sends nothing to the payload.",
)
FLIGHT = Guard(
    "flight-guard",
    "flight-change",
    "Flight cards",
    "Merging this sends nothing to the payload. Compare the digest with that of `pact-card`.",
)
HARDWARE = Guard("hardware-guard", "hardware-change", "Hardware")
CARRIER = Guard("carrier-guard", "carrier-change", "Carrier")
RECORDS = {hardware.PAYLOAD: HARDWARE, hardware.CARRIER: CARRIER}
GUARDS = (CHECKER, DECISION, VOCABULARY, UNIT, ACCEPTANCE, CONFIG, FLIGHT, HARDWARE, CARRIER)


@dataclass(frozen=True)
class Change:
    """One protected change. `whole` tells whether any edit of the file counts."""

    guard: Guard
    path: str
    said: str
    whole: bool = False

    def __str__(self) -> str:
        """Say what changed where."""
        return f"{self.path}: {self.said}" if self.path else self.said


# The settings in a pyproject.toml that decide which tools run and how. A script or entry point can
# take the place of a tool, or load itself into one.
SETTINGS = (
    "tool",
    "dependency-groups",
    "build-system",
    "project scripts",
    "project gui-scripts",
    "project entry-points",
)
# What ordinary work changes in them. `*` stands for any text within one part of a name.
ORDINARY = (
    "tool uv build-backend module-name",
    "project scripts pact-*",
    "project gui-scripts pact-*",
    "revision",  # of the format of uv.lock, which a newer uv raises
    "options exclude-newer",  # when uv.lock was last updated
    "resolution-markers",  # the platforms on which the locked libraries differ
)
# Libraries that no code uses yet. Each comes off the list with its first use.
UNUSED = "tool deptry per_rule_ignores"
# Lists whose entries have names, and are reported as a whole when they come or go.
ENTRIES = ("tool importlinter contracts *", "checks *", "jobs *", "jobs * steps *")
USUAL = (  # where a locked package may come from
    "registry https://pypi.org/simple",
    "https://files.pythonhosted.org",
    "editable packages/*",
    "virtual .",
)
LINKS = {"120000", "160000"}  # the modes that git gives to links and to other repositories
LINK = "\0link to "  # stands in front of the target of a link, in place of the file's content


def matches(key: Key, pattern: str) -> bool:
    """Tell whether a setting is the one a pattern names, or lies below it."""
    parts = pattern.split()
    return len(key) >= len(parts) and all(
        fnmatchcase(name, part) for part, name in zip(parts, key, strict=False)
    )


def named(value: object) -> object:
    """Turn a list whose entries all have different names into a mapping by name."""
    if not isinstance(value, list) or not value:
        return value
    found: dict[str, object] = {}
    for entry in cast("list[object]", value):
        if not isinstance(entry, dict):
            return value
        fields = cast("dict[str, object]", entry)
        action = str(fields.get("uses") or "").partition("@")[0]
        name = fields.get("id") or fields.get("name") or action or None
        if name is None or str(name) in found:
            return value
        found[str(name)] = fields
    return found


def flatten(value: object, key: Key = ()) -> dict[Key, object]:
    """List every setting in nested data under its full name.

    An empty table is listed too: an empty `[tool.ruff]` replaces every setting further up.
    """
    value = named(value)
    if not isinstance(value, dict) or (key and not value):
        return {key: "" if value is None else value}
    found: dict[Key, object] = {}
    for name, inner in cast("dict[object, object]", value).items():
        # YAML reads the `on` of a workflow as true.
        found |= flatten(inner, (*key, "on" if name is True else str(name)))
    return found


def entries(value: object) -> set[str]:
    """Read a list, or a string of words between commas, as a set."""
    if value is None or value == {}:
        return set()
    if isinstance(value, str):
        return {word.strip() for word in value.split(",") if word.strip()}
    if isinstance(value, list):
        return {str(entry) for entry in cast("list[object]", value)}
    return {str(value)}


def show(values: Iterable[str]) -> str:
    """Quote a few names for a message."""
    return ", ".join(f"`{value}`" for value in sorted(values))


def change(old: object, new: object) -> str:
    """Say in a few words how a setting changed."""
    if old is None:
        return f"was added as `{new}`"
    if new is None:
        return "was removed"
    if not isinstance(old, list) or not isinstance(new, list):
        return f"changed from `{old}` to `{new}`"
    gained, lost = entries(new) - entries(old), entries(old) - entries(new)
    said = [f"gained {show(gained)}"] * bool(gained) + [f"lost {show(lost)}"] * bool(lost)
    return " and ".join(said) or "changed its order"


def prefixes(settings: Iterable[Key]) -> set[Key]:
    """List every setting and every group of settings."""
    return {key[:size] for key in settings for size in range(1, len(key) + 1)}


def compare(old: dict[Key, object], new: dict[Key, object]) -> Iterator[str]:
    """Report every setting that differs, except what ordinary work changes."""
    before, after = prefixes(old), prefixes(new)
    told: set[Key] = set()
    for key in sorted(old.keys() | new.keys()):
        was, now = old.get(key), new.get(key)
        if repr(was) == repr(now) or any(matches(key, pattern) for pattern in ORDINARY):
            continue
        if matches(key, UNUSED) and entries(now) <= entries(was):
            continue
        sizes = sorted(len(p.split()) for p in ENTRIES if matches(key, p))
        entry = next((key[:n] for n in sizes if (key[:n] in before) != (key[:n] in after)), None)
        if entry is None:
            yield f"`{' '.join(key)}` {change(was, now)}"
        elif entry not in told:
            told.add(entry)
            yield f"`{' '.join(entry)}` was {'removed' if entry in before else 'added'}"


def tool_settings(text: str) -> dict[Key, object]:
    """Read the settings of a pyproject.toml that the checks depend on."""
    found = flatten(tomllib.loads(text))
    return {key: value for key, value in found.items() if any(matches(key, s) for s in SETTINGS)}


def yaml_settings(text: str) -> dict[Key, object]:
    """Read every setting in a YAML file."""
    return flatten(cast("object", yaml.safe_load(text)) or {})


def settings(path: str, old: str, new: str) -> Iterator[str]:
    """Compare a settings file, unless the path is not one."""
    if PurePosixPath(path).name == "pyproject.toml":
        read = tool_settings
    elif path == CONTRACT or is_any(path, WORKFLOWS):
        read = yaml_settings
    else:
        return
    before = read(old)
    try:
        after = read(new)
    except (tomllib.TOMLDecodeError, yaml.YAMLError) as error:
        yield f"cannot be read: {error}"
        return
    yield from compare(before, after)


def locked(text: str) -> dict[str, list[object]]:
    """List what a lock file says about each package."""
    found: dict[str, list[object]] = {}
    for package in cast("list[dict[str, object]]", tomllib.loads(text).get("package", [])):
        found.setdefault(str(package["name"]), []).append(package)
    return found


def lock_header(text: str) -> dict[Key, object]:
    """Read the settings of a lock file, without the packages."""
    return flatten({k: v for k, v in tomllib.loads(text).items() if k != "package"})


def tool_names(text: str) -> set[str]:
    """List the packages that a pyproject.toml installs only for the checks."""
    groups = cast("dict[str, list[object]]", tomllib.loads(text).get("dependency-groups", {}))
    needs = [need for group in groups.values() for need in group if isinstance(need, str)]
    names = {re.split(r"[^\w.-]", need, maxsplit=1)[0].lower() for need in needs}
    # `pact` is the entry of the whole workspace, which lists the tools to install.
    tools = {re.sub(r"[-_.]+", "-", name) for name in names if not name.startswith("pact-")}
    return tools | {"pact"}


def origins(packages: list[object]) -> set[str]:
    """List where locked packages come from, other than PyPI and this repository."""
    found: set[str] = set()
    for package in cast("list[dict[str, object]]", packages):
        source = cast("dict[str, str]", package.get("source", {}))
        found.add(" ".join(f"{kind} {place}" for kind, place in source.items()))
        files = [package.get("sdist"), *cast("list[object]", package.get("wheels", []))]
        urls = [str(cast("dict[str, object]", file).get("url")) for file in files if file]
        found |= {"/".join(url.split("/")[:3]) for url in urls}
    return {origin for origin in found if not is_any(origin, USUAL)}


def lock_changes(old: Files, new: Files) -> Iterator[str]:
    """Report another version of a checking tool, and packages that are not from PyPI."""
    before = locked(old.get(LOCK, ""))
    try:
        after, header = locked(new.get(LOCK, "")), lock_header(new.get(LOCK, ""))
        came_from = {name: origins(packages) for name, packages in after.items()}
    except (tomllib.TOMLDecodeError, AttributeError, KeyError, TypeError, ValueError) as error:
        yield f"cannot be read: {error!r}"
        return
    yield from compare(lock_header(old.get(LOCK, "")), header)
    tools = tool_names(old.get("pyproject.toml", ""))
    for name in sorted(before.keys() | after.keys()):
        if before.get(name) == after.get(name):
            continue
        if name in tools:
            yield f"`{name}`, which the checks use, changed"
        elif gained := came_from.get(name, set()) - origins(before.get(name, [])):
            yield f"`{name}` now comes from {show(gained)}"


def statements(source: str) -> dict[str, ast.stmt]:
    """Find the top-level statements of a file, keyed by what they say, without layout."""
    return {ast.dump(node): node for node in ast.parse(source).body}


def label(node: ast.stmt) -> str:
    """Name a statement for a message."""
    targets = [*getattr(node, "targets", []), getattr(node, "target", None)]
    names = [getattr(node, "name", None), *targets]
    found = next((getattr(name, "id", name) for name in names if name), None)
    return f"`{found}`" if isinstance(found, str) else f"line {node.lineno}"


def outline(old: str, new: str) -> str:
    """Name the parts of a Python file that differ, or return nothing if none do."""
    try:
        before, after = statements(old), statements(new)
    except SyntaxError as error:
        return f"cannot be read: {error}"
    lost = dict.fromkeys(label(node) for text, node in before.items() if text not in after)
    gained = dict.fromkeys(label(node) for text, node in after.items() if text not in before)
    parts = {
        "changed": [name for name in gained if name in lost],
        "added": [name for name in gained if name not in lost],
        "removed": [name for name in lost if name not in gained],
    }
    return "; ".join(f"{', '.join(names)} {verb}" for verb, names in parts.items() if names)


def watched(path: str, old: str | None, new: str | None) -> Iterator[str]:
    """Report any change to a file that the checks consist of or depend on."""
    if new is None:
        yield "was removed"
    elif old is None and is_any(path, FLOWN):
        yield f"was added, with the digest {hashlib.sha256(new.encode()).hexdigest()}"
    elif old is None:
        yield "was added"
    else:
        compared = book_changes if is_any(path, BOOKS) or path in RECORDS else settings
        found = list(compared(path, old, new))
        detail = outline(old, new) if path.endswith(".py") else ""
        yield from found or [detail or "changed"]


def policy(files: Files, key: str) -> set[str]:
    """Read a guard policy list from pyproject.toml, falling back to .factory/repo.yaml."""
    if text := files.get(POLICY, ""):
        tool = tomllib.loads(text).get("tool", {})
        codecheck = tool.get("codecheck", {}) if isinstance(tool, dict) else {}
        if isinstance(codecheck, dict) and key in codecheck:
            found = entries(codecheck[key])
            if not found:
                raise ValueError(f"{POLICY}: tool.codecheck.{key} is empty")
            return found
    if text := files.get(CONTRACT, ""):
        contract = yaml_settings(text)
        if (key,) in contract:
            found = entries(contract[(key,)])
            if not found:
                raise ValueError(f"{CONTRACT}: {key} is empty")
            return found
    raise ValueError(f"`{key}` is missing from {POLICY} and {CONTRACT}")


def suppressions(path: str, old: str | None, new: str, banned: set[str]) -> Iterator[str]:
    """Report lines that newly switch a check off, such as `noqa` or a skipped test."""
    if not path.endswith(".py"):
        return
    before, after = without_strings(old or ""), without_strings(new)
    for pattern in sorted(banned):
        if len(re.findall(pattern, after)) > len(re.findall(pattern, before)):
            yield f"gained something that switches a check off, matching `{pattern}`"


def hidden(path: str, new: str) -> Iterator[str]:
    """Report a file that Python can load but the checks do not read."""
    written = PurePosixPath(path).suffix
    suffix = written.lower()
    if new.startswith(LINK):
        yield "is a link, and the checks cannot tell what is behind it"
    elif suffix in UNREADABLE:
        yield f"is a `{suffix}` file, which no check reads"
    elif suffix == ".py" and (written != suffix or not is_any(path, CODE)):
        yield "is Python in a place or under a name that the checks do not read"
    elif suffix == ".py" and is_any(path, POSING):
        yield "is code to ship that the checks would take for a test"


def numbers(source: str) -> dict[str, object]:
    """Read the numbers that a Python file names at its top level, such as `LIMIT = 21 * 24`."""
    try:
        body = ast.parse(source).body
    except SyntaxError:
        return {}
    return {
        ast.unparse(target): ast.unparse(node.value)
        for node in body
        if isinstance(node, ast.Assign | ast.AnnAssign) and node.value
        for target in (node.targets if isinstance(node, ast.Assign) else [node.target])
        if any(
            isinstance(part, ast.Constant) and type(part.value) in {int, float}
            for part in ast.walk(node.value)
        )
    }


def number_changes(path: str, old: str, new: str) -> Iterator[Change]:
    """Report every named number in code that ships, so that none stays out of config/ unseen."""
    if not is_any(path, SHIPPED):
        return
    before, after = numbers(old), numbers(new)
    for name in differing(before, after):
        said = f"number in code `{name}` {change(before.get(name), after.get(name))}"
        if name not in before:
            said += "; it belongs in config/ unless it protects hardware or people"
        yield Change(CONFIG, path, said)


def keeper(path: str, old: str | None, new: str | None) -> Guard:
    """Choose the guard of a file of which every change counts."""
    if is_any(path, DECISIONS):
        return DECISION
    if path in {WORDS, SPELLING}:
        return VOCABULARY
    if is_any(path, UNITS) and old is not None and new is not None:
        return UNIT  # a new file of this name would be exempt from a rule, so that is for CHECKER
    if is_any(path, CONFIGURED):
        return CONFIG
    if is_any(path, FLOWN):
        return FLIGHT
    return RECORDS.get(path, ACCEPTANCE if is_any(path, APPROVED) else CHECKER)


def file_changes(path: str, old: str | None, new: str | None, banned: set[str]) -> Iterator[Change]:
    """Report every protected change in one file."""
    if path == flight_ready.LOG:
        entries = flight_ready.log_changes(old or "", new or "")
        yield from (Change(FLIGHT, path, said) for said in entries)
    elif is_any(path, WATCHED):
        guard = keeper(path, old, new)
        yield from (Change(guard, path, said, whole=True) for said in watched(path, old, new))
    yield from number_changes(path, old or "", new or "")
    yield from (Change(CHECKER, path, said) for said in side_effects(path, old, new, banned))


def side_effects(path: str, old: str | None, new: str | None, banned: set[str]) -> Iterator[str]:
    """Report what a file does to the checks, wherever it is."""
    name = PurePosixPath(path).name
    if name == "pyproject.toml":
        yield from settings(path, old or "", new or "")
    if new is None:
        return
    special = OVERRIDES | {"pyproject.toml", ".gitignore", ".ignore"}
    if name not in special and name.lower() in special:
        yield f"is `{name.lower()}` to Windows, but not to the checks elsewhere"
    if name in OVERRIDES:
        yield "can override a tool's settings or change which tests run"
    yield from hidden(path, new)
    yield from suppressions(path, old, new, banned)


def book_settings(path: str, text: str) -> dict[str, dict[str, object]]:
    """Read the fields of every setting in a book: `flight.tracking.exit_angle`.

    In a record of the hardware, these are the parts and the facts: `stage` and `stage.torque`.
    """
    if path in RECORDS:
        return hardware.entries(hardware.read(text))
    found = books.settings(books.read(text)) if text else {}
    return {
        f"{PurePosixPath(path).stem}.{name}": cast("dict[str, object]", fields)
        if isinstance(fields, dict)
        else {"value": fields}
        for name, fields in found.items()
    }


def amount(fields: Mapping[str, object], key: str = "value") -> str:
    """Show a value with its unit, or a range."""
    unit = fields.get("unit")
    shown = f"`{fields.get(key)}`"
    if key == "value" and "min" in fields:
        shown = f"`{fields['min']}` to `{fields.get('max')}`"
    return shown + (f" {unit}" if unit not in {None, books.NO_UNIT} else "")


def unlike(old: Mapping[str, object], new: Mapping[str, object]) -> list[str]:
    """List the settings that differ in any field. Python takes `1` and `true` for equal."""
    names = old.keys() | new.keys()
    return sorted(name for name in names if repr(old.get(name)) != repr(new.get(name)))


def sourced(path: str, text: str, name: str) -> object:
    """Find the source of a setting. A fact about the hardware may take that of its part."""
    if path in RECORDS:
        return hardware.whole(hardware.read(text), name).get("source")
    return book_settings(path, text)[name].get("source")


def setting_change(old: Mapping[str, object], new: Mapping[str, object], source: object) -> str:
    """Say how one setting changed: first what counts most, last the mere explanations."""
    changed = {key for key in old.keys() | new.keys() if repr(old.get(key)) != repr(new.get(key))}
    said: list[str] = []
    if new.get("withheld"):
        return "is withheld, so look at the file itself"
    if changed & {"value", "min", "max", "unit"}:
        said.append(f"changed from {amount(old)} to {amount(new)}")
        if "source" not in changed and source is not None:
            said.append(f"but its source is still `{source}`")
    if "status" in changed:
        said.append(f"was {old.get('status')} and is now {new.get('status')}")
        if new.get("status") == "settled":
            said.append(f"with the source `{source}`")
    if "bench" in changed:
        said.append(f"is tested with {amount(new, 'bench')} instead of {amount(old, 'bench')}")
    if "conflict" in changed:
        said.append(
            f"names the conflict `{new.get('conflict')}` instead of `{old.get('conflict')}`"
        )
    if rest := changed - {"value", "min", "max", "unit", "status", "bench", "conflict"}:
        said.append(f"has another {show(rest)}")
    return ", ".join(said)


def book_changes(path: str, old: str, new: str) -> Iterator[str]:
    """Report every setting of a book that differs."""
    before = readable(path, old)
    try:
        after = book_settings(path, new)
    except ValueError as error:
        yield f"cannot be read: {error}"
        return
    for name in unlike(before, after):
        if name not in before:
            fields = after[name]
            shown = f" as {amount(fields)}" if fields.keys() & {"value", "min"} else ""
            yield f"`{name}` was added{shown}, {fields.get('status', 'as certain as its part')}"
        elif name not in after:
            yield f"`{name}` was removed"
        else:
            yield f"`{name}` {setting_change(before[name], after[name], sourced(path, new, name))}"


def readable(path: str, text: str) -> dict[str, dict[str, object]]:
    """Read the settings of a book, or nothing if it cannot be read."""
    try:
        return book_settings(path, text)
    except ValueError:
        return {}


def unseen(files: Files) -> set[str]:
    """Find Python files that ruff skips, for example because .gitignore names them."""
    sources = {path for path in files if path.endswith(".py")}
    with tempfile.TemporaryDirectory(prefix="guard-") as folder:
        root = Path(folder).resolve()
        (root / ".git").mkdir()  # .gitignore counts only inside a repository
        for path in files:
            name = PurePosixPath(path).name
            settled = name in {"pyproject.toml", ".gitignore", ".ignore"} | OVERRIDES
            if path in sources or settled:
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(files[path] if settled else "", encoding="utf-8")
        done = subprocess.run(
            ["ruff", "check", "--show-files", "--no-cache", "."],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        checked = {
            Path(line).resolve().relative_to(root).as_posix() for line in done.stdout.splitlines()
        }
    return sources - checked


def changes(old: Files, new: Files) -> list[Change]:
    """Compare two versions of the repository and report every protected change."""
    banned = policy(old, "forbid_added")
    found = [
        change
        for path in sorted(old.keys() | new.keys())
        if old.get(path) != new.get(path)
        for change in file_changes(path, old.get(path), new.get(path), banned)
    ]
    found += [Change(CHECKER, LOCK, said) for said in lock_changes(old, new)]
    try:
        skipped = sorted(unseen(new) - unseen(old))
        found += [Change(CHECKER, path, "ruff does not check this file") for path in skipped]
    except subprocess.CalledProcessError as error:
        said = f"ruff cannot read its settings: {str(error.stderr).strip()}"
        found.append(Change(CHECKER, "", said))
    return found


def top_level(text: str) -> dict[str, object]:
    """Read the entries of a TOML file, or nothing if it cannot be read."""
    try:
        return tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return {}


def differing(old: Mapping[str, object], new: Mapping[str, object]) -> list[str]:
    """List the names whose meaning is not the same in both."""
    return sorted(name for name in old.keys() | new.keys() if old.get(name) != new.get(name))


def retired(words: Mapping[str, object]) -> set[str]:
    """List every retired name of a vocabulary."""
    found = [entry.get("retired") for entry in words.values() if isinstance(entry, dict)]
    return {str(name) for names in found if isinstance(names, list) for name in names}


def types(source: str) -> dict[str, object]:
    """Read the types that a Python file defines, also those inside an `if`."""
    found: dict[str, object] = {}
    try:
        nodes = list(ast.walk(ast.parse(source)))
    except SyntaxError:
        return found
    for node in nodes:
        if isinstance(node, ast.ClassDef):
            found[node.name] = ast.dump(node)
        elif isinstance(node, ast.TypeAlias):
            found[node.name.id] = ast.dump(node)
    return found


def spelling_words(text: str) -> set[str]:
    """Read the allowed technical words from a one-word-per-line file."""
    return {word for line in text.splitlines() if (word := line.strip())}


def subjects(guard: Guard, path: str, old: str, new: str) -> list[str]:
    """Name what changed in a file, in the words that the owner knows it by."""
    found: list[str] = []
    if guard is DECISION:
        found = differing(top_level(old), top_level(new))
    elif guard is VOCABULARY and path == SPELLING:
        found = [f"{word} (spelling)" for word in sorted(spelling_words(old) ^ spelling_words(new))]
    elif guard is VOCABULARY:
        before, after = top_level(old), top_level(new)
        freed = sorted(retired(before) - retired(after))
        found = differing(before, after) + [f"{name} (no longer retired)" for name in freed]
    elif path in RECORDS or (guard is CONFIG and is_any(path, BOOKS)):
        found = unlike(readable(path, old), readable(path, new))
    elif guard is UNIT:
        found = differing(types(old), types(new))
    elif guard is CONFIG:
        found = [f"{name} (number in code)" for name in differing(numbers(old), numbers(new))]
        found += differing(types(old), types(new)) if is_any(path, CONFIGURED) else []
    return found or [PurePosixPath(path).name or "settings of ruff"]


def summary(guard: Guard, found: Iterable[Change], old: Files, new: Files) -> list[str]:
    """Name everything that changed under one guard, once each."""
    paths = dict.fromkeys(change.path for change in found if change.guard is guard)
    names = [
        name
        for path in paths
        for name in subjects(guard, path, old.get(path, ""), new.get(path, ""))
    ]
    return list(dict.fromkeys(names))


def footing(files: Files) -> Iterator[str]:
    """Count the settled values of each book that rest on a guess or a simulation, and name them."""
    for path in sorted(path for path in files if is_any(path, BOOKS)):
        try:
            names, settled = books.weak(books.read(files[path]))
        except ValueError:
            continue
        if names:
            rest = f"{len(names)} of {settled} settled values rest on a guess or a simulation"
            yield f"{path}: {rest}: {show(names)}"


def explain(guard: Guard, found: Iterable[Change], base: str, new: Files) -> str:
    """List the changes under one guard, and how to undo them."""
    mine = [change for change in found if change.guard is guard]
    lines = [
        f"{guard.name}: {len(mine)} change{'s' if len(mine) > 1 else ''}",
        *(f"  {change}" for change in mine),
    ]
    if whole := sorted({shlex.quote(change.path) for change in mine if change.whole}):
        command = f"git restore --source={base[:12]} --staged --worktree --"
        lines.append(f"  to undo: {command} {' '.join(whole)}")
    if not all(change.whole for change in mine):
        lines.append("  to undo the others: change back only what is listed")
    if guard.note:
        lines.append(f"  note: {guard.note}")
    if guard is CONFIG:
        lines += [f"  note: {said}" for said in footing(new)]
    if guard in {HARDWARE, CARRIER}:
        record = hardware.readable(new.get(hardware.PAYLOAD, ""))
        lines += [f"  note: {said}" for said in hardware.conflicts(record)]
    return "\n".join(lines)


def git(*arguments: str, given: bytes = b"") -> bytes:
    """Run git and return what it printed."""
    return subprocess.run(["git", *arguments], input=given, check=True, capture_output=True).stdout


def text(content: bytes) -> str:
    """Decode a file, with the same line endings on every machine."""
    return content.decode("utf-8", "replace").replace("\r\n", "\n")


def contents(commit: str) -> dict[str, bytes]:
    """Read every file of a commit. A link, or another repository inside it, is only named."""
    listed = git("ls-tree", "-r", "-z", commit).decode().split("\0")[:-1]
    found: dict[str, bytes] = {}
    items = [(*line.partition("\t")[0].split(), line.partition("\t")[2]) for line in listed]
    blobs = [(sha, path) for mode, _, sha, path in items if mode not in LINKS]
    answer = git("cat-file", "--batch", given="".join(f"{sha}\n" for sha, _ in blobs).encode())
    start = 0
    for _, path in blobs:
        header = answer.index(b"\n", start)
        end = header + 1 + int(answer[start:header].split()[2])
        found[path] = answer[header + 1 : end]
        start = end + 1
    return found | {path: (LINK + sha).encode() for mode, _, sha, path in items if mode in LINKS}


def texts(files: Mapping[str, bytes]) -> dict[str, str]:
    """Decode every file of a version of the repository."""
    return {path: text(content) for path, content in files.items()}


def identities(commit: str) -> dict[str, str]:
    """Read the mode and the exact content of every file of a commit, as git identifies them."""
    listed = git("ls-tree", "-r", "-z", commit).decode().split("\0")[:-1]
    return {path: about for about, _, path in (line.partition("\t") for line in listed)}


def on_disk() -> dict[str, bytes]:
    """Read every file of the working tree that git tracks or would add."""
    listed = git("ls-files", "-z", "--cached", "--others", "--exclude-standard").decode()
    paths = [Path(path) for path in listed.split("\0")[:-1]]
    links = {
        p.as_posix(): LINK.encode() + os.fsencode(p.readlink()) for p in paths if p.is_symlink()
    }
    files = [path for path in paths if path.is_file() and not path.is_symlink()]
    return links | {path.as_posix(): path.read_bytes() for path in files}


def shared_base(base: str, head: str) -> str:
    """Find the commit at which a branch left another."""
    return git("merge-base", base, head).decode().strip()


def main(arguments: list[str]) -> int:
    """Print every protected change by guard, and return the exit code."""
    parser = argparse.ArgumentParser()
    parser.add_argument("base", nargs="?")
    parser.add_argument("head", nargs="?")
    parser.add_argument("--report", action="store_true")
    given = parser.parse_args(arguments)
    if given.base is None and not Path(".git").exists():
        print("nothing to compare with: this is not a git repository")
        return 0
    try:
        target = given.base or nearest(Path())
        base = shared_base(target, given.head or "HEAD")
        left, now = contents(base), contents(given.head) if given.head else on_disk()
        old, new = texts(left), texts(now)
        found = changes(old, new)
        refused = flight_ready.refusals(target.removeprefix("origin/"), contents(target), left, now)
    except (subprocess.CalledProcessError, yaml.YAMLError, ValueError) as error:
        print(f"could not compare: {error}")
        return 2
    print(f"protected changes: {len(found)}")
    for guard in GUARDS:
        if mine := [change for change in found if change.guard is guard]:
            print(f"\n{explain(guard, found, base, new)}")
            print(f"  to accept: the owner adds the label `{guard.label}` to the pull request")
            if given.report:
                names = ", ".join(summary(guard, mine, old, new))
                print(f"note: needs label `{guard.label}`: {names}")
    if found:
        print(
            "\nUndo what the owner did not ask for. Say in the pull request why the rest changed."
        )
    if refused:
        print("\nno label accepts these:")
        print("\n".join(f"  {said}" for said in refused))
    return 1 if refused or (found and not given.report) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
