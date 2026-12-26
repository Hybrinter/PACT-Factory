"""Rename an idea everywhere at once, and retire its old name.

    uv run tools/rename.py OLD NEW     Both as in docs/vocabulary.toml, such as `plume_mask`.

It changes code, tests, documents, file names and the vocabulary, in every spelling: plume_mask,
PlumeMask, PLUME_MASK and "plume mask". Old briefs in specs/ stay as they are. It needs a clean
working tree, so that `git diff` shows the rename alone and `git restore` undoes it.

Do it while the factory builds nothing: its approved tests still use the old name. Afterwards
read the diff for grammar ("a" and "an"), then run fix.py and check.py.
"""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import tokenize
from pathlib import Path

from codecheck import files, vocabulary

ROOT = Path(__file__).resolve().parent.parent
FIELDS = ("means", "not", "unit")


def spell(found: str, new: str, *, code: bool) -> str:
    """Write the new name in the spelling in which the old one was found."""
    parts = new.split("_")
    if len(found) > 1 and found.isupper():
        return "_".join(parts).upper()
    if "_" in found:
        return new
    if "-" in found:
        return "-".join(parts)
    spaced = any(character.isspace() for character in found)
    if code or (not spaced and any(character.isupper() for character in found[1:])):
        return "".join(p.capitalize() for p in parts) if found[0].isupper() else new
    text = " ".join(parts)
    return text[0].upper() + text[1:] if found[0].isupper() else text


def names(path: str, text: str) -> set[tuple[int, int]]:
    """Find where the names of a Python file are, as line and column of every character."""
    if not path.endswith(".py"):
        return set()
    return {
        (token.start[0], column)
        for token in tokenize.generate_tokens(io.StringIO(text).readline)
        if token.type == tokenize.NAME
        for column in range(token.start[1], token.end[1])
    }


def replace(path: str, text: str, old: str, new: str) -> str:
    """Rename in the text of one file."""
    places = names(path, text)

    def write(found: re.Match[str]) -> str:
        line = text.count("\n", 0, found.start()) + 1
        column = found.start() - (text.rfind("\n", 0, found.start()) + 1)
        # In text, a quote, a dot or a slash right beside the name marks it as code or a path.
        before, after = text[: found.start()][-1:], text[found.end() :][:2]
        joined = before in {"`", "_", ".", "/", "["} or re.match(r"[`_/\]]|\.\w", after)
        code = (line, column) in places or bool(joined)
        return spell(found[0], new, code=code)

    return vocabulary.spelling(old).sub(write, text)


def dump(header: str, entries: dict[str, vocabulary.Entry]) -> str:
    """Write the vocabulary in its usual layout. A JSON string is also a TOML string."""
    blocks = [header.strip()]
    for name, entry in sorted(entries.items()):
        lines = [f"[{name}]"]
        lines += [
            f"{key} = {json.dumps(entry[key], ensure_ascii=False)}"
            for key in FIELDS
            if key in entry
        ]
        if words := vocabulary.retired(entry):
            lines.append(f"retired = {json.dumps(sorted(words))}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def refusal(root: Path, old: str, new: str) -> str | None:
    """Say why a rename cannot be done, or return nothing if it can."""
    entries = vocabulary.load(root)
    if old not in entries:
        return f"`{old}` has no entry in {vocabulary.VOCABULARY}"
    if not vocabulary.NAME.fullmatch(new) or new == old:
        return f"`{new}` has to be a new name in lower case, with underscores"
    owner = next((n for n, e in entries.items() if new in vocabulary.retired(e)), old)
    if new in entries or owner != old:
        return f"`{new}` already belongs to [{new if new in entries else owner}]"
    if new in vocabulary.retired(entries[old]):
        return None
    used = [
        f"{path}:{line}"
        for path in files.tracked(root)
        if not path.startswith(vocabulary.SKIPPED)
        for line in vocabulary.uses(path, files.read(root / path) or "", new)
    ]
    if used:
        return f"`{new}` is already used, perhaps for something else: {', '.join(used[:10])}"
    return None


def rename(root: Path, old: str, new: str) -> list[str]:
    """Rename in every file, then in the vocabulary; return the files that changed."""
    changed: list[str] = []
    for path in files.tracked(root):
        text = None if path.startswith(vocabulary.SKIPPED) else files.read(root / path)
        if text is None:
            continue
        written = replace(path, text, old, new)
        target = vocabulary.spelling(old).sub(lambda f: spell(f[0], new, code=True), path)
        if written == text and target == path:
            continue
        (root / path).write_bytes(written.encode())  # keeps the line endings as they were
        if target != path:
            (root / target).parent.mkdir(parents=True, exist_ok=True)
            (root / path).rename(root / target)
        changed.append(target)
    file = root / vocabulary.VOCABULARY
    header = file.read_text(encoding="utf-8").partition("\n\n[")[0]
    entries = vocabulary.load(root)
    entry = entries.pop(old)
    words = {*vocabulary.retired(entry), old} - {new}
    for other in entries.values():
        for key in ("means", "not"):
            if key in other:
                other[key] = replace("", str(other[key]), old, new)
    entries[new] = {**entry, "retired": sorted(words)}
    file.write_text(dump(header, entries), encoding="utf-8", newline="\n")
    return changed


def main(arguments: list[str], root: Path = ROOT) -> int:
    """Rename and say what is left to do, or say why not."""
    if len(arguments) != len(("OLD", "NEW")):
        print(__doc__)
        return 2
    old, new = arguments
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root, check=True, capture_output=True
    )
    problem = "commit or undo your other changes first" if status.stdout else None
    if problem := problem or refusal(root, old, new):
        print(problem)
        return 1
    changed = rename(root, old, new)
    print(f"renamed in {len(changed)} files; `{old}` is now retired")
    if approved := [path for path in changed if path.startswith("tests/acceptance/")]:
        print(f"the owner has to approve the changes to {', '.join(approved)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
