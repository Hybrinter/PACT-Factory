"""Work out which modules a change can affect, and which tests check them.

A change affects the modules it touches and the modules that import those directly. A package's
`__init__.py` only passes names on, so importing from it counts as importing what is behind it.
"""

from __future__ import annotations

import ast
import functools
import re
import subprocess
from dataclasses import dataclass
from typing import TYPE_CHECKING

from codecheck import rules

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

MAIN = "origin/main"
RELEASES = "refs/remotes/origin/release/"
NEAREST = "nearest"  # stands for the branch that the work began from
SOURCES = "packages/*/src/**/*.py"
TESTS = ("packages/*/tests/**/*.py", "tests/**/*.py")
# A change to one of these can affect everything.
SHARED = ("pyproject.toml", "uv.lock", "**/conftest.py", "tools/codecheck/**")


@dataclass(frozen=True)
class Scope:
    """What to check."""

    sources: list[str]
    tests: list[str]
    reason: str = ""


def imported(module: rules.Module) -> set[str]:
    """List every dotted name a module imports."""
    found: set[str] = set()
    for node in ast.walk(module.tree):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found |= {f"{node.module}.{alias.name}" for alias in node.names}
    return found


class Imports:
    """Which files import which source files."""

    def __init__(self, root: Path) -> None:
        """Read every source and test file."""
        sources = [rules.load(root, path) for path in sorted(root.glob(SOURCES))]
        tests = [
            rules.load(root, path)
            for path in sorted({p for pattern in TESTS for p in root.glob(pattern)})
        ]
        names = {module.name: module.path for module in sources}
        self.sources = [module.path for module in sources]
        self.tests = [module.path for module in tests]
        self.used: dict[str, set[str]] = {}
        for module in (*sources, *tests):
            found = {self.find(name, names) for name in imported(module)}
            self.used[module.path] = found - {"", module.path}

    @staticmethod
    def find(name: str, names: dict[str, str]) -> str:
        """Find the file that holds a dotted name, or nothing if it is not ours."""
        while name and name not in names:
            name = name.rpartition(".")[0]
        return names.get(name, "")

    def behind(self, path: str) -> set[str]:
        """List the source files a file imports, looking behind each `__init__.py`."""
        found: set[str] = set()
        pending = list(self.used.get(path, ()))
        while pending:
            other = pending.pop()
            if other in found:
                continue
            found.add(other)
            if other.endswith("__init__.py"):
                pending += self.used[other]
        return found

    def importers(self, paths: Iterable[str], among: list[str]) -> set[str]:
        """List the files that import one of some files directly."""
        wanted = set(paths)
        return {path for path in among if self.behind(path) & wanted}


def git(root: Path, *arguments: str) -> str:
    """Run git and return what it printed."""
    done = subprocess.run(["git", *arguments], cwd=root, check=True, capture_output=True)
    return done.stdout.decode()


def nearest(root: Path) -> str:
    """Find the branch that the work began from: `origin/main`, or a release branch if nearer.

    It is the one that lacks the fewest commits of the working tree. Work on `main` and on a new
    release branch can lack equally many; both then share the same base, so either will do.
    """
    listed = git(root, "for-each-ref", "--format=%(refname:short)", RELEASES).split()
    apart = {
        branch: int(git(root, "rev-list", "--count", f"{branch}..HEAD"))
        for branch in (MAIN, *listed)
    }
    return min(apart, key=lambda branch: apart[branch])


def changed_since(root: Path, commit: str) -> set[str] | None:
    """List the paths that differ between the working tree and where it left a commit.

    Without the repository's history, for example inside a container, that is not known.
    """
    try:
        base = git(root, "merge-base", nearest(root) if commit == NEAREST else commit, "HEAD")
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None
    listed = git(root, "diff", "--name-only", "--no-renames", "-z", base.strip())
    listed += git(root, "ls-files", "--others", "--exclude-standard", "-z")
    return set(listed.split("\0")) - {""}


def changed_paths(root: Path, since: str) -> set[str] | None:
    """List what changed, or nothing if that is not known."""
    return changed_since(root, since) if since else None


@functools.cache
def compiled(pattern: str) -> re.Pattern[str]:
    """Translate a glob. `*` stays within one folder, and `**` stands for any number of them."""
    *folders, last = pattern.split("/")
    parts = ["(?:[^/]+/)*" if part == "**" else f"{one_level(part)}/" for part in folders]
    parts.append(".*" if last == "**" else one_level(last))
    return re.compile("".join(parts), re.DOTALL)


def one_level(part: str) -> str:
    """Translate the part of a glob between two slashes."""
    if part == "*":
        return "[^/]+"
    return "".join("[^/]*" if sign == "*" else re.escape(sign) for sign in part)


def is_any(path: str, patterns: Iterable[str]) -> bool:
    """Tell whether a path matches one of several globs."""
    return any(compiled(pattern).fullmatch(path) for pattern in patterns)


def scope(root: Path, changed: set[str] | None) -> Scope:
    """Choose the source files to check and the test files to check them with."""
    imports = Imports(root)
    if changed is None or any(is_any(path, SHARED) for path in changed):
        shared = sorted(path for path in changed or () if is_any(path, SHARED))
        return Scope(
            imports.sources,
            imports.tests,
            "all files: " + (", ".join(shared[:3]) or "no change history supplied or available"),
        )
    touched: set[str] = set()
    reasons: list[str] = []
    for path in changed:
        if path in imports.sources:
            touched.add(path)
        elif path in imports.tests:
            behind = imports.behind(path)
            touched |= behind
            reasons.append(f"{path} imports {len(behind)} sources")
        elif is_any(path, TESTS) or (path.startswith("packages/") and not path.endswith(".py")):
            # A deleted test, or a data file: nothing says what used it.
            package = "/".join(path.split("/")[:2]) + "/" if path.startswith("packages/") else ""
            reasons.append(f"{path} selects the whole package")
            touched |= {source for source in imports.sources if source.startswith(package)}
    sources = touched | imports.importers(touched, imports.sources)
    helpers = sources | imports.importers(sources, imports.sources)
    reason = (
        f"{len(touched)} touched or imported sources + {len(sources - touched)} direct importers"
    )
    if touched:
        count, source = max(
            (len(imports.importers({path}, imports.sources)), path) for path in touched
        )
        if count:
            reason += f"; {source} has {count} direct importers"
    if reasons:
        reason += "; " + "; ".join(sorted(reasons)[:3])
    return Scope(sorted(sources), sorted(imports.importers(helpers, imports.tests)), reason)
