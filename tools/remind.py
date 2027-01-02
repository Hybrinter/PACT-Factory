"""Remind Claude Code of `pact-graph` when it searches by hand for Python code of this repository.

A hook in .claude/settings.json runs it before each search, with the call on stdin. It never stops
a search. It says nothing if `pact-graph` is not installed, or if no file here defines the name.
"""

import json
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

SEARCHES = {"egrep", "grep", "rg"}
STATEMENT_ENDS = {";", "&&", "||"}
PIPE_ENDS = {"|", "&", "(", ")"}
VALUE_FLAGS = {
    "-A",
    "-B",
    "-C",
    "-D",
    "-M",
    "-T",
    "-d",
    "-f",
    "-g",
    "-m",
    "-t",
    "--after-context",
    "--before-context",
    "--color",
    "--context",
    "--exclude",
    "--exclude-dir",
    "--file",
    "--glob",
    "--iglob",
    "--include",
    "--label",
    "--max-count",
    "--type",
    "--type-not",
}
GLOB_FLAGS = {"--include", "-g", "--glob", "--iglob"}
TYPE_FLAGS = {"-t", "--type"}
NON_PYTHON_ROOTS = {"config", "docs", "hardware", ".github"}
NON_PYTHON_SUFFIXES = {
    ".csv",
    ".html",
    ".json",
    ".log",
    ".md",
    ".png",
    ".svg",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
MIN_CAT_FILES = 2
MIN_CD_TOKENS = 2
MAX_OUTLINE_ITEMS = 3
MAX_LOOKUP_ITEMS = 5
ANCHORS = re.compile(r"\\[bsw<>][*+]?|[\^$()\\]|\[\[:space:\]\][*+]?")
CALL_ANCHORS = re.compile(r"\\[bsw<>][*+]?|[\^$\\]|\[\[:space:\]\][*+]?")
NAMED = re.compile(r"(?:async +)?(def|class|type) +([A-Za-z_]\w*)[:]?")
CALL = re.compile(r"([A-Za-z_]\w*)\(")
CONSTANT = re.compile(r"_*[A-Z][A-Z0-9_]+")
PASCAL = re.compile(r"_*[A-Z][a-z0-9]+(?:[A-Z]\w*)*")
PLAIN = re.compile(r"_*[A-Za-z][a-z0-9]*(?:_\w+|[A-Z]\w*)")
LOWER = re.compile(r"_*[a-z][a-z0-9]{2,}")
OUTLINE_LISTING = re.compile(r"(?:async +)?(def|class)\s*$")
DEF_LINE = re.compile(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_]\w*)\b")
TYPE_LINE = re.compile(r"^type\s+([A-Za-z_]\w*)\b")
CONST_LINE = re.compile(r"^(_*[A-Z][A-Z0-9_]+)\s*[:=]")


def _resolve_dir(current: Path, target: str) -> Path:
    """Resolve a `cd` or `git -C` directory target relative to `current`."""
    candidate = Path(target).expanduser()
    if not candidate.is_absolute():
        candidate = current / candidate
    try:
        resolved = candidate.resolve()
    except OSError:
        return current
    return resolved if resolved.is_dir() else current


def _is_non_python_target(target: str) -> bool:
    """Tell whether a path target clearly points outside Python source."""
    cleaned = target.strip().strip("'\"")
    if not cleaned:
        return False
    path = Path(cleaned)
    if ".cache" in path.parts:
        return True
    if path.suffix.lower() in NON_PYTHON_SUFFIXES:
        return True
    parts = [part for part in path.parts if part not in {".", ".."}]
    return bool(parts) and parts[0] in NON_PYTHON_ROOTS and ".py" not in cleaned


def _is_python_target(target: str) -> bool:
    """Tell whether a path or glob target explicitly points at Python code."""
    cleaned = target.strip().strip("'\"")
    if ".py" in cleaned:
        return True
    parts = set(Path(cleaned).parts)
    return bool(parts & {"packages", "src", "tests", "tools"})


def _tokenize(command: str) -> list[str]:
    """Split a shell command into tokens, or return nothing if quoting is broken."""
    lexer = shlex.shlex(command.replace("\n", " ; "), posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        return list(lexer)
    except ValueError:
        return []


def _split_statements(words: list[str]) -> list[list[str]]:
    """Split tokenized shell words into statements separated by `;`, `&&`, or `||`."""
    statements: list[list[str]] = []
    current: list[str] = []
    for word in words:
        if word in STATEMENT_ENDS:
            if current:
                statements.append(current)
                current = []
        else:
            current.append(word)
    if current:
        statements.append(current)
    return statements


def _search_start(tokens: list[str], directory: Path) -> tuple[int, Path] | None:
    """Find the search command token index and its effective directory."""
    index = 0
    if tokens and tokens[0] == "git":
        index = 1
        while index < len(tokens) and tokens[index].startswith("-"):
            if tokens[index] == "-C" and index + 1 < len(tokens):
                directory = _resolve_dir(directory, tokens[index + 1])
                index += 2
            else:
                index += 1
    if index >= len(tokens) or tokens[index] not in SEARCHES:
        return None
    return index, directory


def _flag_selects_python(flag: str, value: str) -> bool:
    """Tell whether a flag-value pair narrows a search to Python files."""
    return (flag in GLOB_FLAGS and ".py" in value) or (
        flag in TYPE_FLAGS and value in {"py", "python"}
    )


def _scan_search_args(tokens: list[str]) -> tuple[list[str], list[str], bool]:
    """Scan arguments after `grep`/`rg` into patterns, targets, and an explicit-Python flag."""
    patterns_found: list[str] = []
    targets: list[str] = []
    explicit_python = False
    after_dash = False
    position = 0
    while position < len(tokens):
        word = tokens[position]
        if word in PIPE_ENDS:
            break
        if not after_dash and word == "--":
            after_dash = True
            position += 1
            continue
        if not after_dash and word in {"-e", "--regexp"}:
            if position + 1 >= len(tokens):
                break
            patterns_found.append(tokens[position + 1])
            position += 2
            continue
        if not after_dash and word.startswith("--regexp="):
            patterns_found.append(word.removeprefix("--regexp="))
            position += 1
            continue
        if not after_dash and word in VALUE_FLAGS:
            if position + 1 >= len(tokens):
                break
            explicit_python = explicit_python or _flag_selects_python(word, tokens[position + 1])
            position += 2
            continue
        if not after_dash and word.startswith("-"):
            if word.startswith(("--include=", "--glob=")) and ".py" in word:
                explicit_python = True
            position += 1
            continue
        if not patterns_found and not word.isdigit():
            patterns_found.append(word)
        else:
            targets.append(word)
        position += 1
    return patterns_found, targets, explicit_python


def _parse_search(
    tokens: list[str],
    directory: Path,
) -> tuple[Path, list[str], list[str], bool] | None:
    """Extract directory, patterns, targets, and python-target flag from one search command."""
    started = _search_start(tokens, directory)
    if started is None:
        return None
    index, search_dir = started
    patterns_found, targets, explicit_python = _scan_search_args(tokens[index + 1 :])
    if not patterns_found:
        return None
    if targets and all(_is_non_python_target(target) for target in targets):
        return None
    python_target = explicit_python or any(_is_python_target(target) for target in targets)
    return search_dir, patterns_found, targets, python_target


def _parse_multi_cat(tokens: list[str], directory: Path) -> list[str]:
    """List repo `.py` targets when a `cat` command dumps multiple or globbed Python files."""
    if not tokens or tokens[0] != "cat":
        return []
    py_targets: list[str] = []
    has_glob = False
    for word in tokens[1:]:
        if word in PIPE_ENDS or word.startswith((">", "<")):
            break
        if word.startswith("-") or _is_non_python_target(word) or not word.endswith(".py"):
            continue
        if any(char in word for char in "*?[{"):
            has_glob = True
        py_targets.append(word)
    if not has_glob and len(py_targets) < MIN_CAT_FILES:
        return []
    return [
        target
        for target in py_targets
        if any(char in target for char in "*?[{") or (directory / target).expanduser().is_file()
    ]


def patterns(command: str) -> list[str]:
    """List what a shell command searches files for. A search of another command's output is not."""
    found: list[str] = []
    for statement in _split_statements(_tokenize(command)):
        parsed = _parse_search(statement, Path())
        if parsed:
            found.extend(parsed[1])
    return found


def names(pattern: str, *, python_target: bool = False) -> dict[str, str]:
    """Give each Python name in a search pattern the lookup that answers it."""
    found: dict[str, str] = {}
    for part in re.split(r"\\?\|", pattern):
        call_text = CALL_ANCHORS.sub("", part).strip()
        text = ANCHORS.sub("", part).strip()
        if match := NAMED.fullmatch(text):
            found[match[2]] = "explore"
        elif match := CALL.fullmatch(call_text):
            found.setdefault(match[1], "callers")
        elif CONSTANT.fullmatch(text):
            found.setdefault(text, "explore")
        elif (
            PASCAL.fullmatch(text)
            or PLAIN.fullmatch(text)
            or (python_target and LOWER.fullmatch(text))
        ):
            found.setdefault(text, "callers")
    return found


def _is_outline_listing(pattern: str) -> bool:
    """Tell whether a search pattern just lists `def` or `class` headers."""
    parts = [ANCHORS.sub("", part).strip() for part in re.split(r"\\?\|", pattern)]
    non_empty = [part for part in parts if part]
    return bool(non_empty) and all(OUTLINE_LISTING.fullmatch(part) for part in non_empty)


def _git_root(directory: Path) -> Path | None:
    """Return the Git checkout root for `directory`, or nothing outside a repository."""
    if not directory.is_dir():
        return None
    done = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=directory,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if done.returncode != 0 or not done.stdout.strip():
        return None
    return Path(done.stdout.strip())


def defined_in(candidates: set[str], directory: Path) -> set[str]:
    """Return the subset of `candidates` defined in Python files of the checkout."""
    if not candidates or _git_root(directory) is None:
        return set()
    joined = "|".join(re.escape(name) for name in sorted(candidates))
    regex = rf"(^\s*(async\s+)?(def|class)\s+({joined})\b|^type\s+({joined})\b|^({joined})\s*[:=])"
    search = [
        "git",
        "grep",
        "--untracked",
        "--exclude-standard",
        "-hE",
        regex,
        "--",
        ":/*.py",
    ]
    done = subprocess.run(
        search,
        cwd=directory,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if done.returncode != 0:
        return set()
    matched: set[str] = set()
    for line in done.stdout.splitlines():
        if (
            (match := DEF_LINE.match(line))
            or (match := TYPE_LINE.match(line))
            or (match := CONST_LINE.match(line))
        ):
            matched.add(match[1])
    return matched & candidates


def defined(name: str, directory: str) -> bool:
    """Tell whether a Python file of the checkout defines the name."""
    return name in defined_in({name}, Path(directory))


def _outline_targets(targets: list[str], directory: Path) -> list[str]:
    """Normalize repo `.py` targets for an `outline` suggestion."""
    root = _git_root(directory)
    if root is None:
        return []
    out: list[str] = []
    for target in targets:
        cleaned = target.strip().strip("'\"")
        if not cleaned or _is_non_python_target(cleaned):
            continue
        if any(char in cleaned for char in "*?[{"):
            resolved = (directory / Path(cleaned).parent).expanduser().resolve()
            if resolved.is_relative_to(root):
                out.append(resolved.relative_to(root).as_posix())
            continue
        resolved = (directory / cleaned).expanduser().resolve()
        if resolved.is_relative_to(root) and resolved.exists():
            out.append(resolved.relative_to(root).as_posix())
    return list(dict.fromkeys(out))


def _collect_grep_tool(given: dict[str, object], base_dir: Path) -> dict[str, list[str]]:
    """Collect grouped lookups for a Claude Code `Grep` tool call."""
    grouped: dict[str, list[str]] = {"explore": [], "callers": [], "outline": []}
    path_arg = str(given.get("path") or "")
    glob_arg = str(given.get("glob") or "")
    if path_arg and _is_non_python_target(path_arg) and ".py" not in glob_arg:
        return grouped
    search_dir = _resolve_dir(base_dir, path_arg) if path_arg else base_dir
    python_target = _is_python_target(path_arg) or ".py" in glob_arg
    pattern = str(given["pattern"])
    wanted = names(pattern, python_target=python_target)
    present = defined_in(set(wanted), search_dir)
    for name, mode in wanted.items():
        if name in present and name not in grouped[mode]:
            grouped[mode].append(name)
    if not any(grouped.values()) and _is_outline_listing(pattern) and path_arg:
        grouped["outline"].extend(_outline_targets([path_arg], base_dir)[:MAX_OUTLINE_ITEMS])
    return grouped


def _record_search(
    parsed: tuple[Path, list[str], list[str], bool],
    by_dir: dict[Path, dict[str, str]],
    outline_dirs: list[tuple[Path, list[str]]],
) -> None:
    """Merge one parsed search statement into `by_dir` and `outline_dirs`."""
    search_dir, found_patterns, targets, python_target = parsed
    bucket = by_dir.setdefault(search_dir, {})
    for pattern in found_patterns:
        for name, mode in names(pattern, python_target=python_target).items():
            if mode == "explore" or name not in bucket:
                bucket[name] = mode
        if _is_outline_listing(pattern) and targets:
            outline_dirs.append((search_dir, targets))


def _collect_bash(command: str, base_dir: Path) -> dict[str, list[str]]:
    """Collect grouped lookups for a shell command, tracking `cd` across statements."""
    current = base_dir
    by_dir: dict[Path, dict[str, str]] = {}
    outline_dirs: list[tuple[Path, list[str]]] = []
    for statement in _split_statements(_tokenize(command)):
        if (
            len(statement) >= MIN_CD_TOKENS
            and statement[0] == "cd"
            and not statement[1].startswith("-")
        ):
            current = _resolve_dir(current, statement[1])
        elif parsed := _parse_search(statement, current):
            _record_search(parsed, by_dir, outline_dirs)
        elif cat_targets := _parse_multi_cat(statement, current):
            outline_dirs.append((current, cat_targets))
    grouped: dict[str, list[str]] = {"explore": [], "callers": [], "outline": []}
    for search_dir, wanted in by_dir.items():
        present = defined_in(set(wanted), search_dir)
        for name, mode in wanted.items():
            if name in present and name not in grouped[mode]:
                grouped[mode].append(name)
    for search_dir, targets in outline_dirs:
        for item in _outline_targets(targets, search_dir)[:MAX_OUTLINE_ITEMS]:
            if item not in grouped["outline"]:
                grouped["outline"].append(item)
    return grouped


def reminder(call: dict[str, object]) -> str:
    """Say which lookups answer a search, or nothing."""
    given = call.get("tool_input")
    if not isinstance(given, dict):
        return ""
    base_dir = Path(str(call.get("cwd", ".")))
    grouped = (
        _collect_grep_tool(given, base_dir)
        if "pattern" in given
        else _collect_bash(str(given.get("command", "")), base_dir)
    )
    lookups = [
        f"`pact-graph {mode} {' '.join(items[:MAX_LOOKUP_ITEMS])}`"
        for mode, items in grouped.items()
        if items
    ]
    if not lookups:
        return ""
    return (
        f"AGENTS.md: look up Python code with pact-graph before grep. Here: {', '.join(lookups)}. "
        "`explore` prints definitions, `callers` lists calls, `outline` lists a file's symbols. "
        "For another checkout, add `--path DIRECTORY`."
    )


def main() -> int:
    """Answer the hook."""
    text = reminder(json.load(sys.stdin)) if shutil.which("pact-graph") else ""
    if text:
        answer = {"hookEventName": "PreToolUse", "additionalContext": text}
        print(json.dumps({"hookSpecificOutput": answer}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
