"""List the files of the repository, for checks that read every kind of file."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

# Folders that are never part of the repository, for where git cannot say what is.
CACHES = {"__pycache__", "build", "dist"}
HIDDEN = {".claude", ".factory", ".githooks", ".github"}


def tracked(root: Path) -> list[str]:
    """List every file that git tracks or would add, as paths below the root.

    The factory's container has no git history. There, every file counts except those in caches.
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
