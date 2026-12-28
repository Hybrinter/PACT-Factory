"""Reading a clean checkout of this repository, so that a digest names what was really used."""

import subprocess
from dataclasses import dataclass
from pathlib import Path

RELEASES = "refs/remotes/origin/release/"


@dataclass(frozen=True, slots=True, kw_only=True)
class Checkout:
    """One version of the repository.

    Attributes:
        commit: Its full number.
        files: The content of every file by path, as it is on the disk.
    """

    commit: str
    files: dict[str, bytes]


def _git(root: Path, *arguments: str) -> str:
    """Run git and return what it printed."""
    command = ["git", "-C", str(root), *arguments]
    return subprocess.run(command, check=True, capture_output=True).stdout.decode()


def read_checkout(root: Path) -> Checkout:
    """Read a version of the repository that anyone can look up later.

    Args:
        root: The folder of the repository.

    Returns:
        The current commit with its files.

    Raises:
        ValueError: If a file was changed or added without a commit, or this is no repository.
    """
    try:
        changed = _git(root, "status", "--porcelain")
        commit = _git(root, "rev-parse", "HEAD").strip()
        paths = _git(root, "ls-files", "-z").split("\0")[:-1]
    except subprocess.CalledProcessError as error:
        raise ValueError(f"{root} is no repository with a commit") from error
    if changed:
        raise ValueError(f"commit or remove these first:\n{changed.rstrip()}")
    return Checkout(commit=commit, files={path: (root / path).read_bytes() for path in paths})


def release_branches(root: Path) -> tuple[str, ...]:
    """List the release branches whose newest version is checked out.

    Args:
        root: The folder of the repository. Git knows only what the last `git fetch` brought.

    Returns:
        Names on GitHub, such as `release/1.0`. Nothing if this is another version.

    Raises:
        ValueError: If this is no repository.
    """
    listing = ["for-each-ref", "--points-at", "HEAD", "--format=%(refname:lstrip=3)", RELEASES]
    try:
        return tuple(_git(root, *listing).split())
    except subprocess.CalledProcessError as error:
        raise ValueError(f"{root} is no repository with a commit") from error
