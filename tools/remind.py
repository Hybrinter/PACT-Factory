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

SEARCHES = {"egrep", "grep", "rg"}
ENDS = {"|", "||", "&", "&&", ";", "(", ")"}
ANCHORS = re.compile(r"\\[bsw<>][*+]?|[\^$()\\]|\[\[:space:\]\][*+]?")
NAMED = re.compile(r"(?:async +)?(def|class) +([A-Za-z_]\w*)[:]?")
# A plain word can be prose. One with an underscore or an inner capital is the name of code.
PLAIN = re.compile(r"_*[A-Za-z][a-z0-9]*(?:_\w+|[A-Z]\w*)")


def patterns(command: str) -> list[str]:
    """List what a shell command searches files for. A search of another command's output is not."""
    lexer = shlex.shlex(command.replace("\n", " ; "), posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        words = list(lexer)
    except ValueError:
        return []
    found = []
    for place, word in enumerate(words):
        if word not in SEARCHES or (place and words[place - 1] == "|"):
            continue
        for later in words[place + 1 :]:
            if later in ENDS:
                break
            if not later.startswith("-") and not later.isdigit():
                found.append(later)
                break
    return found


def names(pattern: str) -> dict[str, str]:
    """Give each Python name in a search pattern the lookup that answers it."""
    found = {}
    for part in re.split(r"\\?\|", pattern):
        text = ANCHORS.sub("", part).strip()
        if match := NAMED.fullmatch(text):
            found[match[2]] = "explore"
        elif PLAIN.fullmatch(text):
            found.setdefault(text, "callers")
    return found


def defined(name: str, directory: str) -> bool:
    """Tell whether a Python file of the checkout defines the name."""
    search = ["git", "grep", "-qE", rf"^\s*(async )?(def|class) {name}\b", "--", ":/*.py"]
    return subprocess.run(search, cwd=directory, check=False, capture_output=True).returncode == 0


def reminder(call: dict[str, object]) -> str:
    """Say which lookups answer a search, or nothing."""
    given = call.get("tool_input")
    if not isinstance(given, dict):
        return ""
    searched = [str(given["pattern"])] if "pattern" in given else patterns(given.get("command", ""))
    wanted = {name: mode for pattern in searched for name, mode in names(pattern).items()}
    lookups = [
        f"`pact-graph {mode} {name}`"
        for name, mode in wanted.items()
        if defined(name, str(call.get("cwd", ".")))
    ]
    if not lookups:
        return ""
    return (
        f"AGENTS.md: look up Python code with pact-graph before grep. Here: {', '.join(lookups)}. "
        "`explore` prints a definition, `callers` lists its calls. "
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
