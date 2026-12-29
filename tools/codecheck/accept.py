"""Decide for each guard whether the owner accepted its changes, and tell GitHub.

    python tools/codecheck/accept.py        Only in .github/workflows/guard.yml.

It compares a pull request with its target, which is `main` or a release branch, and posts a commit
status for each guard that it touches, such as `decision-guard`. The status `guard` sums them up,
and is the one that `main` requires. So a new guard needs only a label, and no edit of the workflow
or of the rules for `main`.

GitHub attaches a status to a commit, not to a pull request, and one commit can be in several. So
every status for a release branch names it, as in `guard (release/1.0)`: a success there says
nothing about `main`. An acceptance counts only for the pull request in which the label was added.

ACCEPT    An approver adds the label of a guard. The status then holds a fingerprint of the changes:
          each file as it is on the target and in the pull request, and which
          pull request it is.
KEEP      After a push, the acceptance holds if the label is still there and the fingerprint is the
          same as on the commit before. If not, the label is taken off.
WITHDRAW  Anyone removes the label.

No label helps a flight card that is not ready (flight_ready.py). `guard` then fails and says so.

Quoraxial can write statuses and labels too. So only statuses by GitHub Actions count, and only
labels that an approver added. The exit code is 0 when the statuses were posted, whatever they say,
and 2 when the versions could not be compared, which blocks the pull request.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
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
class Found:
    """What one guard found. `mark` is the fingerprint of the changes, or empty without any."""

    guard: Guard
    mark: str
    names: list[str]


@dataclass(frozen=True)
class Verdict:
    """What to say about one guard."""

    guard: Guard
    passed: bool
    text: str
    fingerprint: str = ""
    drop_label: bool = False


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


def fingerprint(event: Event, guarded: Iterable[Change], old: guard.Files, new: guard.Files) -> str:
    """Identify changes by their pull request, what they say, and the files on both sides."""
    parts = sorted(
        [change.path, change.said, old.get(change.path, ""), new.get(change.path, "")]
        for change in guarded
    )
    whole = [event.target, event.number, parts]
    return hashlib.sha256(json.dumps(whole).encode()).hexdigest()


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
        return Verdict(kind, passed=True, text=fit("Accepted: ", names, ""), fingerprint=mark)
    if before not in {None, mark}:
        start, end = "Changed since it was accepted: ", f". The owner adds {kind.label} again"
    elif kind.label in past.labels and not stale:
        start = f"{kind.subject} changed: "
        end = f". The owner removes {kind.label} and adds it again"
    else:
        start = f"{kind.subject} changed: "
        end = f". Undo, or the owner adds {kind.label}"
    return Verdict(kind, passed=False, text=fit(start, names, end), drop_label=stale)


def total(verdicts: Iterable[Verdict], refused: list[str]) -> tuple[bool, str]:
    """Sum up what the guards say, and what no label can accept."""
    if refused:
        return False, fit("No label accepts this: ", refused, "")
    verdicts = list(verdicts)
    if waiting := [verdict.guard.label for verdict in verdicts if not verdict.passed]:
        return False, fit("Waiting for: ", waiting, "")
    accepted = [verdict.guard.name for verdict in verdicts if verdict.fingerprint]
    return True, fit("Accepted: ", accepted, "") if accepted else "Nothing protected changed"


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
    server, repository = os.environ["GITHUB_SERVER_URL"], os.environ["GITHUB_REPOSITORY"]
    link = f"{server}/{repository}/actions/runs/{os.environ['GITHUB_RUN_ID']}"
    link += f"{MARK}{mark}" if mark else ""
    fields = {"context": name, "state": state, "description": text, "target_url": link}
    api(f"statuses/{commit}", "POST", **fields)


def drop(number: int, label: str) -> None:
    """Take a label off. If that fails the statuses still hold, so only say so."""
    try:
        api(f"issues/{number}/labels/{quote(label)}", "DELETE")
    except subprocess.CalledProcessError as error:
        print(f"could not remove the label `{label}`: {error.stderr}")


def compare(event: Event) -> tuple[list[Verdict], list[str]]:
    """Compare the pull request with its target, print what changed, and judge each guard."""
    target = f"origin/{event.target}"
    base = guard.shared_base(target, event.head)
    left, pulled = guard.contents(base), guard.contents(event.head)
    old, new = guard.texts(left), guard.texts(pulled)
    contract = guard.yaml_settings(guard.git("show", f"{target}:{guard.CONTRACT}").decode())
    approvers = guard.entries(contract.get(("approvers",)))
    found = guard.changes(old, new)
    old_files, new_files = guard.identities(base), guard.identities(event.head)
    past = recall(event)
    verdicts: list[Verdict] = []
    for kind in GUARDS:
        mine = [change for change in found if change.guard is kind]
        mark = fingerprint(event, mine, old_files, new_files) if mine else ""
        names = guard.summary(kind, mine, old, new)
        verdict = judge(Found(kind, mark, names), event, past, approvers)
        if mine or kind.name in past.posted or verdict.drop_label:
            verdicts.append(verdict)
        if mine:
            print(f"## {'Accepted, leave as it is' if verdict.passed else 'Not accepted'}")
            print(f"```\n{guard.explain(kind, mine, base, new)}\n```\n")
    refused = flight_ready.refusals(event.target, guard.contents(target), left, pulled)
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
    return 0


if __name__ == "__main__":
    sys.exit(main())
