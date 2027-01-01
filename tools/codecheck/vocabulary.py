"""Hold everyone to one name for each idea, as listed in docs/vocabulary.toml.

    python tools/codecheck/vocabulary.py [ROOT]

ENTRY    Every entry is complete, short and in order, and no name means two things.
RETIRED  No file uses a retired name, in any spelling: old_name, OldName, old-name or
         "old name". A retired name of one word counts only in Python names, because it
         may be an ordinary word elsewhere.

It cannot see that two new names stand for the same idea. The exit code is 0 when nothing was
found, 1 when something was, and 2 when the vocabulary is missing or empty.
"""

from __future__ import annotations

import keyword
import re
import sys
import tomllib
from pathlib import Path
from typing import cast

# `python -P` leaves out this file's own directory, so that nothing there can hide a library.
sys.path.append(str(Path(__file__).resolve().parents[1]))

from codecheck import files
from codecheck.files import without_strings
from codecheck.rules import Finding

VOCABULARY = "docs/vocabulary.toml"
UNITS = "packages/common/src/pact/common/contracts/units.py"
# Approved briefs, flight cards and their results stay as they are.
SKIPPED = ("specs/", "config/cards/", "uv.lock", VOCABULARY)
TEXTS = ("means", "not", "unit")
LONGEST = 160
NAME = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*")

type Entry = dict[str, object]


def load(root: Path) -> dict[str, Entry]:
    """Read every entry of the vocabulary."""
    return cast("dict[str, Entry]", tomllib.loads((root / VOCABULARY).read_text(encoding="utf-8")))


def retired(entry: Entry) -> list[str]:
    """List the names that an entry retires."""
    names = entry.get("retired", [])
    return [str(name) for name in cast("list[object]", names)] if isinstance(names, list) else []


def spelling(name: str) -> re.Pattern[str]:
    """Match a name in every spelling, alone or inside a longer name, with an optional plural."""
    parts = name.split("_")
    loose = r"[\s_-]*".join(parts)
    camel = "".join(part.capitalize() for part in parts)
    return re.compile(rf"(?<![A-Za-z0-9])(?i:{loose})(?=s?(?![A-Za-z0-9]))|{camel}(?=s?(?![a-z]))")


def lines_matching(text: str, pattern: re.Pattern[str]) -> list[int]:
    """List the lines of a text that match a compiled pattern."""
    return [text.count("\n", 0, found.start()) + 1 for found in pattern.finditer(text)]


def uses(path: str, text: str, name: str) -> list[int]:
    """List the lines of a file that use a name."""
    if "_" not in name:
        text = without_strings(text) if path.endswith(".py") else ""
    return lines_matching(text, spelling(name))


def entry_problems(name: str, entry: Entry, units: str) -> list[str]:
    """Say what is wrong with one entry by itself."""
    found = [f"`{key}` is not a field" for key in entry if key not in {*TEXTS, "retired"}]
    if not entry.get("means"):
        found.append("say what it `means`")
    for key in TEXTS:
        text = entry.get(key, "")
        if not isinstance(text, str) or "\n" in text:
            found.append(f"`{key}` has to be one line of text")
        elif len(text) > LONGEST:
            found.append(f"`{key}` has {len(text)} characters; {LONGEST} are allowed")
    words = entry.get("retired", [])
    if not isinstance(words, list) or not all(isinstance(word, str) for word in words):
        found.append('`retired` has to be a list of names, such as ["old_name"]')
    if "unit" in entry and not re.search(rf"\bclass {entry['unit']}\(", units):
        found.append(f"`{entry['unit']}` is not a unit in units.py")
    if keyword.iskeyword(name):
        found.append("this is a word of Python itself; choose a longer name")
    bad = [word for word in (name, *retired(entry)) if not NAME.fullmatch(word)]
    return found + [f"write `{word}` in lower case, with underscores" for word in bad]


def vocabulary_problems(entries: dict[str, Entry], units: str) -> list[str]:
    """Check every entry, and that no name means two things."""
    found = [
        f"[{name}] {problem}"
        for name, entry in entries.items()
        for problem in entry_problems(name, entry, units)
    ]
    if list(entries) != sorted(entries):
        found.append("put the entries in alphabetical order")
    owners: dict[str, str] = {}
    for name, entry in entries.items():
        for word in retired(entry):
            if word in entries:
                found.append(f"[{name}] `{word}` is retired here and has an entry of its own")
            if word in owners:
                found.append(f"[{name}] `{word}` is already retired under [{owners[word]}]")
            owners[word] = name
    return found


def check(root: Path) -> list[Finding]:
    """Check the vocabulary, then look for retired names in every file and file name."""
    entries = load(root)
    units = (root / UNITS).read_text(encoding="utf-8")
    found = [Finding(VOCABULARY, 1, "ENTRY", p) for p in vocabulary_problems(entries, units)]
    renamed = {word: name for name, entry in entries.items() for word in retired(entry)}
    single = [(word, name, spelling(word)) for word, name in renamed.items() if "_" not in word]
    multi = [(word, name, spelling(word)) for word, name in renamed.items() if "_" in word]
    for path in files.tracked(root):
        if path.startswith(SKIPPED):
            continue
        text = files.read(root / path) or ""
        for word, name, pattern in multi:
            message = f"`{word}` is retired; write `{name}`"
            lines = lines_matching(text, pattern)
            if pattern.search(path):
                lines.append(1)
            found += [Finding(path, line, "RETIRED", message) for line in lines]
        if single and path.endswith(".py"):
            code = without_strings(text)
            for word, name, pattern in single:
                message = f"`{word}` is retired; write `{name}`"
                found += [
                    Finding(path, line, "RETIRED", message)
                    for line in lines_matching(code, pattern)
                ]
    return sorted(set(found))


def main(arguments: list[str]) -> int:
    """Print every finding and return the exit code."""
    root = Path(arguments[0] if arguments else ".").resolve()
    if not (root / VOCABULARY).is_file() or not load(root):
        print(f"{VOCABULARY} is missing or empty")
        return 2
    found = check(root)
    for finding in found:
        print(finding)
    print(f"{len(found)} problems")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
