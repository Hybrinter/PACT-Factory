"""Fix what can be fixed without judgment: formatting, import order and other safe corrections.

It also copies what each setting means from the code into the settings books in config/, and
makes the module of fixed values from config/books/fixed_values.json.

uv run tools/fix.py            Fix every file.
uv run tools/fix.py --edited   Format the one file that a Claude Code hook names on stdin.
uv run tools/fix.py --commit   Fix the files about to be committed, and stop if any changed.
"""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOOKS = [sys.executable, "-P", "tools/codecheck/books.py"]


def ruff(*arguments: str) -> int:
    """Run ruff in the repository and return its exit code."""
    return subprocess.run(["ruff", *arguments], cwd=ROOT, check=False).returncode


def fix(paths: list[str]) -> int:
    """Apply every safe fix, then format. What is left is for `check.py` to report."""
    ruff("check", "--fix-only", "--quiet", *paths)
    return ruff("format", "--quiet", *paths)


def edited() -> int:
    """Format one file in the middle of a change.

    Unused imports stay, because the code that uses them may be the next edit.
    """
    path = Path(json.load(sys.stdin).get("tool_input", {}).get("file_path", "")).resolve()
    if path.suffix != ".py" or not path.is_file() or not path.is_relative_to(ROOT):
        return 0
    ruff("check", "--fix-only", "--quiet", "--select", "I", str(path))
    ruff("format", "--quiet", str(path))
    return 0


def commit() -> int:
    """Fix the staged Python files. Changed ones must be staged again, so the commit stops."""
    listed = subprocess.run(
        ["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z", "--", "*.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    names = [name for name in listed.stdout.split("\0") if name and (ROOT / name).is_file()]
    if not names:
        return 0
    before = {name: (ROOT / name).read_bytes() for name in names}
    code = fix(names)
    changed = [name for name in names if (ROOT / name).read_bytes() != before[name]]
    if changed:
        print("These files were fixed. Stage them again, then commit:", *changed, sep="\n  ")
        return 1
    return code


def main(arguments: list[str]) -> int:
    """Choose what to fix."""
    if arguments == ["--edited"]:
        return edited()
    if arguments == ["--commit"]:
        return commit()
    code = fix(arguments or ["."])
    return subprocess.run([*BOOKS, "--write"], cwd=ROOT, check=False).returncode or code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
