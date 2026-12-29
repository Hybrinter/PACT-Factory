"""List the files of the repository, for checks that read every kind of file."""

from __future__ import annotations

import io
import os
import subprocess
import tokenize
from pathlib import Path

# Folders that are never part of the repository, for where git cannot say what is.
CACHES = {"__pycache__", "build", "dist"}
HIDDEN = {".claude", ".githooks", ".github"}
STRINGS = {tokenize.STRING, tokenize.FSTRING_MIDDLE}


def tracked(root: Path) -> list[str]:
    """List every file that git tracks or would add, as paths below the root.

    Outside a git repository (for example, in isolated temporary-directory tests), every file
    counts except those in caches.
    """
    command = ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
    if (root / ".git").exists():
        listed = subprocess.run(command, cwd=root, check=True, capture_output=True).stdout
        names = {name for name in os.fsdecode(listed).split("\0") if name}
        return sorted(name for name in names if (root / name).is_file())
    found: list[str] = []
    for folder, below, names in os.walk(root):
        below[:] = [n for n in below if n not in CACHES and (n[:1] != "." or n in HIDDEN)]
        found += [(Path(folder) / name).relative_to(root).as_posix() for name in names]
    return sorted(found)


def read(path: Path) -> str | None:
    """Read a text file, or return nothing if it does not hold plain text."""
    content = path.read_bytes()
    if b"\0" in content:
        return None
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return None


def without_strings(source: str) -> str:
    """Blank out the text inside strings, which can mention a name or suppression safely."""
    parts: list[str] = []
    row, column = 1, 0
    try:
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.start[0] != row:
                column = 0
            parts.append(" " * (token.start[1] - column))
            parts.append("''" if token.type in STRINGS else token.string)
            row, column = token.end
    except (tokenize.TokenError, SyntaxError):
        return source
    return "".join(parts)
