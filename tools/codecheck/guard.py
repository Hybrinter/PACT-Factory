"""Find changes that make a check weaker than it is on `main`.

    python tools/codecheck/guard.py                 The working tree against origin/main.
    python tools/codecheck/guard.py BASE HEAD       One commit against another.
        --labeled-by LOGIN                          Accept the changes if LOGIN is an approver.

It reads both versions as text and never runs them, so CI can run the version on `main`
against a pull request that changes the guard itself. Settings are compared one by one: some
may only grow, some only shrink. Any other change to a setting, and any change to the
checkers, is reported, because nothing here can tell whether it is weaker.

The exit code is 0 when no check is weaker or the changes were accepted, 1 when one is, and 2
when the two versions could not be compared.
"""

from __future__ import annotations

import argparse
import ast
import io
import re
import subprocess
import sys
import tempfile
import tokenize
import tomllib
from enum import Enum, auto
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, cast

# `python -P` leaves out this file's own directory, so that nothing there can hide a library.
sys.path.append(str(Path(__file__).resolve().parents[1]))

import yaml

from codecheck.scope import is_any

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

LABEL = "weaker-checks-approved"
ADVICE = f"""
Undo these changes, unless the owner asked for them. In that case say so in the pull request.
The owner accepts them by adding the label `{LABEL}`, before approving."""

CONTRACT = ".factory/repo.yaml"
WORKFLOWS = (".github/workflows/*.yml", ".github/workflows/*.yaml")
FROZEN = (  # any change is reported, new files included
    ".factory/Containerfile",
    "CODEOWNERS",
    ".github/CODEOWNERS",
    "docs/CODEOWNERS",
)
CHECKERS = ("tools/codecheck/**",)  # new files are fine
EXAMPLES = ("tools/tests/**", "tests/acceptance/**")  # what is there must stay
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
    ".importlinter",
    ".coveragerc",
    ".coveragerc.toml",
    ".codespellrc",
}
TOOLS = {
    "codecheck",
    "codespell",
    "coverage",
    "deptry",
    "importlinter",
    "pyrefly",
    "pytest",
    "ruff",
}
STRINGS = {tokenize.STRING, tokenize.FSTRING_MIDDLE}

type Key = tuple[str, ...]
type Files = Mapping[str, str]


class Rule(Enum):
    """Which changes to a setting are harmless."""

    ANY = auto()
    GROW = auto()  # a list that may only gain entries
    SHRINK = auto()  # a list that may only lose entries
    RAISE = auto()  # a number that may only go up
    LOWER = auto()  # a number that may only go down
    ERROR = auto()  # may only become "error"
    NONE = auto()


# The first pattern that matches a setting decides. `*` stands for one part, and a pattern
# also matches everything below it. A setting that no pattern matches may not change.
RULES: dict[str, dict[str, Rule]] = {
    "pyproject.toml": {
        "codecheck powerful": Rule.GROW,
        "ruff src": Rule.GROW,
        "ruff line-length": Rule.LOWER,
        "ruff exclude": Rule.SHRINK,
        "ruff extend-exclude": Rule.SHRINK,
        "ruff lint select": Rule.GROW,
        "ruff lint extend-select": Rule.GROW,
        "ruff lint ignore": Rule.SHRINK,
        "ruff lint extend-ignore": Rule.SHRINK,
        "ruff lint exclude": Rule.SHRINK,
        "ruff lint per-file-ignores": Rule.SHRINK,
        "ruff lint extend-per-file-ignores": Rule.SHRINK,
        "ruff lint mccabe max-complexity": Rule.LOWER,
        "ruff lint pylint": Rule.LOWER,
        "pyrefly project-includes": Rule.GROW,
        "pyrefly project-excludes": Rule.SHRINK,
        "pyrefly search-path": Rule.ANY,
        "pyrefly errors": Rule.ERROR,
        "pytest testpaths": Rule.GROW,
        "pytest pythonpath": Rule.ANY,
        "pytest markers": Rule.ANY,
        "pytest minversion": Rule.ANY,
        "pytest timeout": Rule.LOWER,
        "coverage run source_dirs": Rule.GROW,
        "coverage run omit": Rule.SHRINK,
        "coverage report omit": Rule.SHRINK,
        "coverage report exclude_lines": Rule.SHRINK,
        "coverage report exclude_also": Rule.SHRINK,
        "coverage report fail_under": Rule.RAISE,
        "coverage report show_missing": Rule.ANY,
        "coverage report skip_covered": Rule.ANY,
        "importlinter root_packages": Rule.GROW,
        "importlinter contracts * name": Rule.ANY,
        "importlinter contracts * source_modules": Rule.GROW,
        "importlinter contracts * forbidden_modules": Rule.GROW,
        "importlinter contracts * ignore_imports": Rule.SHRINK,
        "codespell skip": Rule.SHRINK,
        "codespell ignore-words-list": Rule.SHRINK,
        "deptry known_first_party": Rule.ANY,
        "deptry": Rule.SHRINK,
    },
    "contract": {
        "version": Rule.ANY,
        "format": Rule.ANY,
        "report": Rule.ANY,
        "environment resources": Rule.ANY,
        "environment data": Rule.ANY,
        "environment seed_env": Rule.ANY,
        "environment changed_env": Rule.ANY,
        "checks * timeout": Rule.ANY,
        "protected": Rule.GROW,
        "forbid_added": Rule.GROW,
        "components max_changed_lines": Rule.LOWER,
    },
    "workflow": {
        "name": Rule.ANY,
        "env UV_VERSION": Rule.ANY,
        "jobs * timeout-minutes": Rule.ANY,
        "jobs * needs": Rule.GROW,
        "jobs * strategy matrix os": Rule.GROW,
    },
}
# Lists whose entries have names. A new entry is fine: it adds a check.
ENTRIES = ("importlinter contracts *", "checks *", "jobs *", "jobs * steps *")


def matches(key: Key, pattern: str) -> bool:
    """Tell whether a setting is the one a pattern names, or lies below it."""
    parts = pattern.split()
    return len(key) >= len(parts) and all(
        part in ("*", name) for part, name in zip(parts, key, strict=False)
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
        # The version of an action is left out, so that updating one is not reported.
        name = fields.get("id") or fields.get("name")
        if uses := fields.get("uses"):
            action = str(uses).partition("@")[0]
            fields = {**fields, "uses": action}
            name = name or action
        if name is None or str(name) in found:
            return value
        found[str(name)] = fields
    return found


def flatten(value: object, key: Key = ()) -> dict[Key, object]:
    """List every setting in nested data under its full name."""
    value = named(value)
    if not isinstance(value, dict):
        return {key: "" if value is None else value}
    found: dict[Key, object] = {}
    for name, inner in cast("dict[object, object]", value).items():
        # YAML reads the `on` of a workflow as true.
        found |= flatten(inner, (*key, "on" if name is True else str(name)))
    return found


def entries(value: object) -> set[str]:
    """Read a list, or a string of words between commas, as a set."""
    if value is None:
        return set()
    if isinstance(value, str):
        return {word.strip() for word in value.split(",") if word.strip()}
    if isinstance(value, list):
        return {str(entry) for entry in cast("list[object]", value)}
    return {str(value)}


def number(value: object) -> float | None:
    """Read a number, also when it is written as text."""
    try:
        return float(str(value))
    except ValueError:
        return None


def show(values: Iterable[str]) -> str:
    """Quote a few names for a message."""
    return ", ".join(f"`{value}`" for value in sorted(values))


def harm(rule: Rule, old: object, new: object) -> str | None:
    """Say how a changed setting is weaker, or return nothing if it is not."""
    before, after = number(old), number(new)
    match rule:
        case Rule.GROW:
            lost = entries(old) - entries(new)
            if lost:
                return f"lost {show(lost)}"
            return "was removed" if new is None else None
        case Rule.SHRINK:
            gained = entries(new) - entries(old)
            return f"gained {show(gained)}" if gained else None
        case Rule.RAISE:
            fine = after is not None and (old is None or (before is not None and after >= before))
        case Rule.LOWER:
            fine = after is not None and (old is None or (before is not None and after <= before))
        case Rule.ERROR:
            fine = new == "error"
        case Rule.ANY | Rule.NONE:
            fine = rule is Rule.ANY
    if fine:
        return None
    if old is None:
        return f"was added as `{new}`"
    return "was removed" if new is None else f"changed from `{old}` to `{new}`"


def prefixes(settings: Iterable[Key]) -> set[Key]:
    """List every setting and every group of settings."""
    return {key[:size] for key in settings for size in range(1, len(key) + 1)}


def compare(kind: str, old: dict[Key, object], new: dict[Key, object]) -> Iterator[str]:
    """Report every setting that is weaker, or that nothing here can judge."""
    before, after = prefixes(old), prefixes(new)
    removed: set[Key] = set()
    for key in sorted(old.keys() | new.keys()):
        if repr(old.get(key)) == repr(new.get(key)):
            continue
        sizes = sorted(len(p.split()) for p in ENTRIES if matches(key, p))
        changed = next((key[:n] for n in sizes if (key[:n] in before) != (key[:n] in after)), None)
        if changed is not None:
            if changed in before and changed not in removed:
                removed.add(changed)
                yield f"`{' '.join(changed)}` was removed"
            continue
        rule = next((r for p, r in RULES[kind].items() if matches(key, p)), Rule.NONE)
        found = harm(rule, old.get(key), new.get(key))
        if found:
            yield f"`{' '.join(key)}` {found}"


def tool_settings(text: str) -> dict[Key, object]:
    """Read the settings of the checking tools from a pyproject.toml."""
    tools = cast("dict[str, object]", tomllib.loads(text).get("tool", {}))
    return flatten({name: value for name, value in tools.items() if name in TOOLS})


def yaml_settings(text: str) -> dict[Key, object]:
    """Read every setting in a YAML file."""
    return flatten(cast("object", yaml.safe_load(text)) or {})


def settings(path: str, old: str | None, new: str | None) -> Iterator[str]:
    """Compare a settings file, unless the path is not one."""
    if PurePosixPath(path).name == "pyproject.toml":
        kind, read = "pyproject.toml", tool_settings
    elif path == CONTRACT:
        kind, read = "contract", yaml_settings
    elif is_any(path, WORKFLOWS):
        kind, read = "workflow", yaml_settings
        if old is None:
            yield "a new workflow could report a check as passed in its place"
            return
    else:
        return
    if new is None:
        if read(old or ""):
            yield "was removed"
        return
    before = read(old or "")
    try:
        after = read(new)
    except (tomllib.TOMLDecodeError, yaml.YAMLError) as error:
        yield f"cannot be read: {error}"
        return
    yield from compare(kind, before, after)


def statements(source: str) -> dict[str, ast.stmt]:
    """Find the top-level statements of a file, keyed by what they say, without layout."""
    body = ast.parse(source).body
    return {ast.dump(node): node for node in body if not isinstance(node, ast.Expr)}


def examples(path: str, old: str | None, new: str | None) -> Iterator[str]:
    """Require that existing tests and examples stay as they are; new ones are fine."""
    if old is None or not is_any(path, EXAMPLES):
        return
    if new is None:
        yield "was removed"
    elif not path.endswith(".py"):
        yield "changed"
    else:
        try:
            kept = statements(new)
        except SyntaxError as error:
            yield f"cannot be read: {error}"
            return
        for text, node in statements(old).items():
            if text not in kept:
                name = getattr(node, "name", None)
                what = f"`{name}`" if name else f"the statement on line {node.lineno}"
                yield f"{what} changed or was removed"


def without_strings(source: str) -> str:
    """Blank out the text inside strings, which can mention a suppression without being one."""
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


def suppressions(path: str, old: str | None, new: str | None, banned: set[str]) -> Iterator[str]:
    """Report lines that newly switch a check off, such as `noqa` or a skipped test."""
    if new is None or not path.endswith(".py"):
        return
    before, after = without_strings(old or ""), without_strings(new)
    for pattern in sorted(banned):
        if len(re.findall(pattern, after)) > len(re.findall(pattern, before)):
            yield f"gained something that switches a check off, matching `{pattern}`"


def file_problems(path: str, old: str | None, new: str | None, banned: set[str]) -> Iterator[str]:
    """Report how one changed file makes a check weaker."""
    if is_any(path, FROZEN) or (old is not None and is_any(path, CHECKERS)):
        yield "was removed" if new is None else "changed, and nothing here can tell how"
    if PurePosixPath(path).name in OVERRIDES and new is not None:
        yield "can override a tool's settings or change which tests run"
    yield from settings(path, old, new)
    yield from examples(path, old, new)
    yield from suppressions(path, old, new, banned)


def unseen(files: Files) -> list[str]:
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
    return sorted(sources - checked)


def problems(old: Files, new: Files) -> list[str]:
    """Compare two versions of the repository and report every check that is weaker."""
    contract = yaml_settings(old.get(CONTRACT, ""))
    banned = entries(contract.get(("forbid_added",)))
    found = [
        f"{path}: {problem}"
        for path in sorted(old.keys() | new.keys())
        if old.get(path) != new.get(path)
        for problem in file_problems(path, old.get(path), new.get(path), banned)
    ]
    try:
        found += [f"{path}: ruff does not check this file" for path in unseen(new)]
    except subprocess.CalledProcessError as error:
        found.append(f"ruff cannot read its settings: {str(error.stderr).strip()}")
    return found


def git(*arguments: str, given: bytes = b"") -> bytes:
    """Run git and return what it printed."""
    return subprocess.run(["git", *arguments], input=given, check=True, capture_output=True).stdout


def text(content: bytes) -> str:
    """Decode a file, with the same line endings on every machine."""
    return content.decode("utf-8", "replace").replace("\r\n", "\n")


def at_commit(commit: str) -> dict[str, str]:
    """Read every file of a commit."""
    listed = git("ls-tree", "-r", "-z", commit).decode().split("\0")[:-1]
    found: dict[str, str] = {}
    blobs = [line.partition("\t") for line in listed if line.split()[1] == "blob"]
    answer = git(
        "cat-file", "--batch", given="".join(f"{b[0].split()[2]}\n" for b in blobs).encode()
    )
    start = 0
    for _, _, path in blobs:
        header = answer.index(b"\n", start)
        end = header + 1 + int(answer[start:header].split()[2])
        found[path] = text(answer[header + 1 : end])
        start = end + 1
    return found


def on_disk() -> dict[str, str]:
    """Read every file of the working tree that git tracks or would add."""
    listed = git("ls-files", "-z", "--cached", "--others", "--exclude-standard").decode()
    paths = [path for path in listed.split("\0")[:-1] if Path(path).is_file()]
    return {path: text(Path(path).read_bytes()) for path in paths}


def main(arguments: list[str]) -> int:
    """Print every weaker check and return the exit code."""
    parser = argparse.ArgumentParser()
    parser.add_argument("base", nargs="?")
    parser.add_argument("head", nargs="?")
    parser.add_argument("--labeled-by", default="")
    given = parser.parse_args(arguments)
    if given.base is None and not Path(".git").exists():
        print("nothing to compare with: this is not a git repository")
        return 0
    try:
        shared = git("merge-base", given.base or "origin/main", given.head or "HEAD")
        old = at_commit(shared.decode().strip())
        found = problems(old, at_commit(given.head) if given.head else on_disk())
    except (subprocess.CalledProcessError, yaml.YAMLError, tomllib.TOMLDecodeError) as error:
        print(f"could not compare: {error}")
        return 2
    print("\n".join([*found, f"weaker checks: {len(found)}"]))
    if not found:
        return 0
    approvers = entries(yaml_settings(old.get(CONTRACT, "")).get(("approvers",)))
    if given.labeled_by in approvers:
        print(f"accepted by {given.labeled_by}")
        return 0
    print(ADVICE)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
