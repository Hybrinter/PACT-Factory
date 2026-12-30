"""Decide for each guard whether the owner accepted its changes, and tell GitHub.

    python tools/codecheck/accept.py        Only in .github/workflows/guard.yml.

It compares a pull request with its target, which is `main` or a release branch, and posts a commit
status for each guard that it touches, such as `decision-guard`. The status `guard` sums them up,
and is the one that `main` requires. So a new guard needs only a label, and no edit of the workflow
or of the rules for `main`. It also maintains one display-only summary comment on pull requests
that touch guarded files.

GitHub attaches a status to a commit, not to a pull request, and one commit can be in several. So
every status for a release branch names it, as in `guard (release/1.0)`: a success there says
nothing about `main`. An acceptance counts only for the pull request in which the label was added.

ACCEPT    An approver adds the label of a guard. The status then holds a fingerprint of the changes:
          each file as it is on the target and in the pull request (or, for `docs/decisions/*.toml`,
          each changed decision entry with its file mode and header verified), and which pull
          request it is.
KEEP      After a push, the acceptance holds if the label is still there and the fingerprint is the
          same as on the commit before. If not, the label is taken off.
WITHDRAW  Anyone removes the label.

No label helps a flight card that is not ready (flight_ready.py). `guard` then fails and says so.

Quoraxial can write statuses, labels and PR comments too. So only statuses by GitHub Actions count,
only labels that an approver added count, and acceptance state is never read from the comment. The
exit code is 0 when the statuses were posted, whatever they say, and 2 when the versions could not
be compared, which blocks the pull request.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import quote

# `python -P` leaves out this file's own directory, so that nothing there can hide a library.
sys.path.append(str(Path(__file__).resolve().parents[1]))

import yaml

from codecheck import flight_ready, guard
from codecheck.guard import GUARDS, Change, Guard

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

MAIN = "main"
AUTHOR = "github-actions[bot]"
MARK = "#accepted-"  # stands in front of the fingerprint, at the end of the link of a status
LONGEST = 140  # characters that GitHub allows in the text of a status
PAGE_SIZE = 100
MAX_PAGES = 50
CARD_MARKER = "<!-- pact-guard -->"
MAX_CARD = 20_000
MAX_LISTED = 8
REGULAR_MODE = "100644"
ZERO_WIDTH = chr(0x200B)
SECTION_HEAD = re.compile(r"^\[([A-Za-z0-9_-]+)\][ \t]*(?:#.*)?$")
TILDE_RUN = re.compile(r"~{3,}")


@dataclass(frozen=True)
class Event:
    """What happened to the pull request."""

    action: str
    number: int
    target: str  # the branch into which it would be merged
    head: str
    before: str  # the head until this push, or the same head if this was no push
    label: str
    sender: str
    first_run: bool  # a run that someone repeats must not accept anything again


@dataclass(frozen=True)
class Past:
    """What was known before this event."""

    labels: frozenset[str]
    accepted: Mapping[str, str]  # for each guard, the fingerprint that was accepted
    posted: frozenset[str]  # the guards that already have a status on this commit


@dataclass(frozen=True)
class Snapshot:
    """Git identities and decoded texts of one commit."""

    identities: guard.Files
    texts: guard.Files


@dataclass(frozen=True)
class Found:
    """What one guard found. `mark` is the fingerprint of the changes, or empty without any."""

    guard: Guard
    mark: str
    names: list[str]
    detail: str = ""


@dataclass(frozen=True)
class Verdict:
    """What to say about one guard."""

    guard: Guard
    passed: bool
    text: str
    fingerprint: str = ""
    drop_label: bool = False
    names: tuple[str, ...] = ()
    detail: str = ""


def read_event(event: dict[str, Any], attempt: str) -> Event:
    """Pick out what matters from what GitHub says about an event."""
    head = str(event["pull_request"]["head"]["sha"])
    return Event(
        action=str(event["action"]),
        number=int(event["number"]),
        target=str(event["pull_request"]["base"]["ref"]),
        head=head,
        before=str(event["before"]) if event["action"] == "synchronize" else head,
        label=str(event.get("label", {}).get("name", "")),
        sender=str(event["sender"]["login"]),
        first_run=attempt == "1",
    )


def fit(start: str, names: Iterable[str], end: str) -> str:
    """Write a text of allowed length that lists as many names as fit."""
    names = list(names)
    for shown in range(len(names), -1, -1):
        rest = len(names) - shown
        listed = ", ".join(names[:shown])
        more = f"{' and ' if shown else ''}{rest} more" if rest else ""
        if len(text := f"{start}{listed}{more}{end}") <= LONGEST:
            return text
    return f"{start}{len(names)}{end}"[:LONGEST]


def title(name: str, target: str) -> str:
    """Name a status so that it cannot be taken for that of another branch."""
    return name if target == MAIN else f"{name} ({target})"


def file_mode(identity: str) -> str:
    """Extract the git file mode from a `git ls-tree` identity string."""
    return identity.split(" ", 1)[0] if identity else ""


def split_blocks(text: str) -> tuple[str, dict[str, str]] | None:
    """Split raw text into header lines and non-duplicate top-level `[KEY]` section blocks."""
    header_lines: list[str] = []
    blocks: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        if match := SECTION_HEAD.match(line):
            key = match.group(1)
            if key in blocks:
                return None
            current = key
            blocks[key] = [line]
        elif current is None:
            header_lines.append(line)
        else:
            blocks[current].append(line)
    header = "\n".join(header_lines).rstrip("\n")
    sections = {key: "\n".join(lines).rstrip("\n") for key, lines in blocks.items()}
    return header, sections


def toml_sections(text: str) -> tuple[str, dict[str, str]] | None:
    """Split a flat TOML file into its header and round-trip-verified top-level section blocks."""
    try:
        parsed = tomllib.loads(text)
    except tomllib.TOMLDecodeError:
        return None
    split = split_blocks(text) if all(isinstance(v, dict) for v in parsed.values()) else None
    if split is None or set(split[1]) != set(parsed):
        return None
    header, sections = split
    try:
        header_ok = not tomllib.loads(header)
        blocks_ok = all(tomllib.loads(block) == {k: parsed[k]} for k, block in sections.items())
    except tomllib.TOMLDecodeError:
        return None
    return (header, sections) if header_ok and blocks_ok else None


def decision_part(path: str, old: Snapshot, new: Snapshot) -> list[object] | None:
    """Build an entry-level fingerprint payload for one decision file, or None to fall back."""
    old_mode, new_mode = (
        file_mode(old.identities.get(path, "")),
        file_mode(new.identities.get(path, "")),
    )
    if old_mode != REGULAR_MODE or new_mode != REGULAR_MODE:
        return None
    old_split = toml_sections(old.texts.get(path, ""))
    new_split = toml_sections(new.texts.get(path, ""))
    if old_split is None or new_split is None or old_split[0] != new_split[0]:
        return None
    old_sections, new_sections = old_split[1], new_split[1]
    deltas = [
        [key, old_sections.get(key), new_sections.get(key)]
        for key in sorted(old_sections.keys() | new_sections.keys())
        if old_sections.get(key) != new_sections.get(key)
    ]
    return ["entries", path, old_mode, new_mode, deltas] if deltas else None


def fingerprint(event: Event, guarded: Iterable[Change], old: Snapshot, new: Snapshot) -> str:
    """Identify changes by their pull request and files, or verified decision entries."""
    parts: list[list[object]] = []
    for change in guarded:
        old_id = old.identities.get(change.path, "")
        new_id = new.identities.get(change.path, "")
        entry = decision_part(change.path, old, new) if change.guard is guard.DECISION else None
        parts.append(entry or ["file", change.path, change.said, old_id, new_id])
    parts.sort(key=lambda item: json.dumps(item, sort_keys=True))
    whole = [event.target, event.number, parts]
    return hashlib.sha256(json.dumps(whole, sort_keys=True).encode()).hexdigest()


def judge(found: Found, event: Event, past: Past, approvers: set[str]) -> Verdict:
    """Decide about one guard."""
    kind, mark, names = found.guard, found.mark, found.names
    about_this = event.label == kind.label
    added = about_this and event.action == "labeled"
    removed = about_this and event.action == "unlabeled"
    before = past.accepted.get(kind.name)
    # A label that is there after its removal, or without an earlier status, was added since. The
    # run for that event still waits and decides about it.
    waits = removed or before is None
    stale = kind.label in past.labels and (added or not waits)
    if not mark:
        return Verdict(kind, passed=True, text=f"{kind.subject}: no change", drop_label=stale)
    fresh = added and event.first_run and event.sender in approvers
    kept = kind.label in past.labels and before == mark and not removed
    if fresh or kept:
        return Verdict(
            kind,
            passed=True,
            text=fit("Accepted: ", names, ""),
            fingerprint=mark,
            names=tuple(names),
            detail=found.detail,
        )
    if before not in {None, mark}:
        start, end = "Changed since it was accepted: ", f". The owner adds {kind.label} again"
    elif kind.label in past.labels and not stale:
        start = f"{kind.subject} changed: "
        end = f". The owner removes {kind.label} and adds it again"
    else:
        start = f"{kind.subject} changed: "
        end = f". Undo, or the owner adds {kind.label}"
    return Verdict(
        kind,
        passed=False,
        text=fit(start, names, end),
        drop_label=stale,
        names=tuple(names),
        detail=found.detail,
    )


def total(verdicts: Iterable[Verdict], refused: list[str]) -> tuple[bool, str]:
    """Sum up what the guards say, and what no label can accept."""
    if refused:
        return False, fit("No label accepts this: ", refused, "")
    verdicts = list(verdicts)
    if waiting := [verdict.guard.label for verdict in verdicts if not verdict.passed]:
        return False, fit("Waiting for: ", waiting, "")
    accepted = [verdict.guard.name for verdict in verdicts if verdict.fingerprint]
    return True, fit("Accepted: ", accepted, "") if accepted else "Nothing protected changed"


def safe_cell(text: str) -> str:
    """Escape untrusted text for a Markdown table cell and defang mentions."""
    cleaned = text.replace("\r", " ").replace("\n", " ").replace("@", f"@{ZERO_WIDTH}")
    for char in ("\\", "|", "`", "<", ">", "[", "]", "*", "_"):
        cleaned = cleaned.replace(char, f"\\{char}")
    return cleaned


def safe_fence(text: str) -> str:
    """Keep untrusted text from closing a `~~~~` fenced code block or pinging users."""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").replace("@", f"@{ZERO_WIDTH}")
    return TILDE_RUN.sub(
        lambda m: " ".join(m.group(0)[i : i + 2] for i in range(0, len(m.group(0)), 2)),
        cleaned,
    )


def card_status(verdict: Verdict) -> str:
    """Summarize one guard verdict's status for the sticky PR card."""
    if verdict.passed:
        return "Accepted"
    if verdict.text.startswith("Changed since it was accepted:"):
        return "Re-label needed"
    return "Waiting"


def format_items(names: Iterable[str]) -> str:
    """Format changed item names for a Markdown table cell with a bounded item count."""
    items = list(names)
    shown = [safe_cell(name) for name in items[:MAX_LISTED]]
    if extra := len(items) - len(shown):
        shown.append(f"(+{extra} more)")
    return ", ".join(shown) or "-"


def render_card(event: Event, verdicts: Iterable[Verdict], refused: list[str], run_url: str) -> str:
    """Render a display-only Markdown summary card for a pull request."""
    verdict_list = list(verdicts)
    active = [verdict for verdict in verdict_list if verdict.detail]
    _, headline = total(verdict_list, refused)
    target = safe_cell(event.target)
    footer = (
        f"\nEvaluated `{event.head[:7]}` against `{target}` ([workflow run]({run_url})). "
        "Display only -- commit statuses are authoritative.\n"
    )
    if not active and not refused:
        return f"{CARD_MARKER}\n### Guard summary -- Nothing protected changed\n{footer}"
    top_lines = [CARD_MARKER, f"### Guard summary -- {safe_cell(headline)}", ""]
    if refused:
        top_lines.append("**Blocked -- no label accepts these:**")
        top_lines.extend(f"- {safe_cell(item)}" for item in refused)
        top_lines.append("")
    if active:
        top_lines += ["| Guard | Status | Label | Changed |", "| --- | --- | --- | --- |"]
        top_lines.extend(
            f"| `{v.guard.name}` | {card_status(v)} | `{v.guard.label}` | {format_items(v.names)} |"
            for v in active
        )
        top_lines.append("")
    top = "\n".join(top_lines)
    cutoff = "\n... (truncated; see the workflow run for the full output)"
    body = f"{top}{footer}"
    if active:
        prefix = "<details>\n<summary>Details, notes, and undo commands</summary>\n\n~~~~text\n"
        suffix = "\n~~~~\n\n</details>\n"
        details_text = "\n\n".join(safe_fence(verdict.detail) for verdict in active)
        budget = MAX_CARD - len(top) - len(footer) - len(prefix) - len(suffix) - 1
        if budget >= len(details_text):
            body = f"{top}\n{prefix}{details_text}{suffix}{footer}"
        elif budget > len(cutoff) + 40:
            trimmed = details_text[: budget - len(cutoff)].rstrip() + cutoff
            body = f"{top}\n{prefix}{trimmed}{suffix}{footer}"
    if len(body) > MAX_CARD:
        keep = max(MAX_CARD - len(footer) - len(cutoff), 0)
        body = f"{body[:keep].rstrip()}{cutoff}{footer}"[:MAX_CARD]
    return body


def api(path: str, method: str = "GET", **fields: str) -> str:
    """Ask GitHub, and return its answer."""
    given = [part for key, value in fields.items() for part in ("-f", f"{key}={value}")]
    where = f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"
    command = ["gh", "api", "--method", method, where, *given]
    return subprocess.run(command, check=True, capture_output=True, encoding="utf-8").stdout


def pages(path: str) -> list[dict[str, Any]]:
    """Read every page of a GitHub list endpoint."""
    found: list[dict[str, Any]] = []
    for page in range(1, MAX_PAGES + 1):
        chunk = cast(
            "list[dict[str, Any]]",
            json.loads(api(f"{path}?per_page={PAGE_SIZE}&page={page}")),
        )
        found += chunk
        if len(chunk) < PAGE_SIZE:
            return found
    raise ValueError(f"{path} has more than {MAX_PAGES * PAGE_SIZE} entries")


def run_link() -> str:
    """Build the URL of the current GitHub Actions workflow run."""
    server, repository = os.environ["GITHUB_SERVER_URL"], os.environ["GITHUB_REPOSITORY"]
    return f"{server}/{repository}/actions/runs/{os.environ['GITHUB_RUN_ID']}"


def statuses(commit: str) -> dict[str, dict[str, Any]]:
    """Read the newest status of each name that GitHub Actions gave a commit."""
    listed = pages(f"commits/{commit}/statuses")
    ours = [status for status in listed if (status["creator"] or {}).get("login") == AUTHOR]
    return {status["context"]: status for status in reversed(ours)}  # GitHub lists the newest first


def recall(event: Event) -> Past:
    """Read the labels, and what was accepted on the commit before."""
    names = {title(kind.name, event.target): kind.name for kind in GUARDS}
    accepted = {
        names[name]: str(status["target_url"]).partition(MARK)[2]
        for name, status in statuses(event.before).items()
        if name in names and status["state"] == "success" and MARK in str(status["target_url"])
    }
    labels = pages(f"issues/{event.number}/labels")
    return Past(
        labels=frozenset(str(label["name"]) for label in labels),
        accepted=accepted,
        posted=frozenset(names[name] for name in statuses(event.head) if name in names),
    )


def post(commit: str, name: str, state: str, text: str, mark: str = "") -> None:
    """Give a commit a status that links to this run."""
    link = f"{run_link()}{MARK}{mark}" if mark else run_link()
    fields = {"context": name, "state": state, "description": text, "target_url": link}
    api(f"statuses/{commit}", "POST", **fields)


def drop(number: int, label: str) -> None:
    """Take a label off. If that fails the statuses still hold, so only say so."""
    try:
        api(f"issues/{number}/labels/{quote(label)}", "DELETE")
    except subprocess.CalledProcessError as error:
        print(f"could not remove the label `{label}`: {error.stderr}")


def find_card(number: int) -> dict[str, Any] | None:
    """Find the bot's existing sticky summary comment on a pull request, if any."""
    for comment in pages(f"issues/{number}/comments"):
        author = (comment.get("user") or {}).get("login")
        if author == AUTHOR and CARD_MARKER in str(comment.get("body") or ""):
            return comment
    return None


def sync_card(event: Event, verdicts: Iterable[Verdict], refused: list[str]) -> None:
    """Create or update the display-only summary comment without ever blocking statuses."""
    verdict_list = list(verdicts)
    active = [verdict for verdict in verdict_list if verdict.detail]
    try:
        existing = find_card(event.number)
        if not active and not refused and existing is None:
            return
        body = render_card(event, verdict_list, refused, run_link())
        if existing is not None:
            if str(existing.get("body") or "") != body:
                api(f"issues/comments/{existing['id']}", "PATCH", body=body)
        else:
            api(f"issues/{event.number}/comments", "POST", body=body)
    except (subprocess.CalledProcessError, KeyError, TypeError, ValueError) as error:
        print(f"could not update the summary comment: {error}")


def compare(event: Event) -> tuple[list[Verdict], list[str]]:
    """Compare the pull request with its target, print what changed, and judge each guard."""
    target = f"origin/{event.target}"
    base = guard.shared_base(target, event.head)
    tip, left, pulled = guard.contents(target), guard.contents(base), guard.contents(event.head)
    old, new = guard.texts(left), guard.texts(pulled)
    approvers = guard.policy(guard.texts(tip), "approvers")
    found = guard.changes(old, new)
    old_snap = Snapshot(guard.identities(base), old)
    new_snap = Snapshot(guard.identities(event.head), new)
    past = recall(event)
    verdicts: list[Verdict] = []
    for kind in GUARDS:
        mine = [change for change in found if change.guard is kind]
        mark = fingerprint(event, mine, old_snap, new_snap) if mine else ""
        names = guard.summary(kind, mine, old, new)
        detail = guard.explain(kind, mine, base, new) if mine else ""
        verdict = judge(Found(kind, mark, names, detail), event, past, approvers)
        if mine or kind.name in past.posted or verdict.drop_label:
            verdicts.append(verdict)
        if mine:
            print(f"## {'Accepted, leave as it is' if verdict.passed else 'Not accepted'}")
            print(f"```\n{detail}\n```\n")
    refused = flight_ready.refusals(event.target, tip, left, pulled)
    if refused:
        listed = "\n".join(refused)
        print(f"## No label accepts this\n```\n{listed}\n```\n")
    return verdicts, refused


def main() -> int:
    """Judge the event that started this run, and post a status for each guard and for all."""
    content = Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8")
    event = read_event(json.loads(content), os.environ["GITHUB_RUN_ATTEMPT"])
    try:
        verdicts, refused = compare(event)
    except (subprocess.CalledProcessError, yaml.YAMLError, ValueError) as error:
        print(f"could not compare: {error} {getattr(error, 'stderr', '')}")
        said = "The changes could not be compared. See the details"
        post(event.head, title("guard", event.target), "error", said)
        return 2
    for verdict in verdicts:
        state = "success" if verdict.passed else "pending"
        name = title(verdict.guard.name, event.target)
        post(event.head, name, state, verdict.text, verdict.fingerprint)
    passed, text = total(verdicts, refused)
    state = "success" if passed else ("failure" if refused else "pending")
    post(event.head, title("guard", event.target), state, text)
    print(text)
    for verdict in verdicts:
        if verdict.drop_label:
            drop(event.number, verdict.guard.label)
    sync_card(event, verdicts, refused)
    return 0


if __name__ == "__main__":
    sys.exit(main())
