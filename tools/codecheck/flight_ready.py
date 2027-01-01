"""Refuse a flight card that is not ready, whatever labels the owner added.

guard.py and accept.py use this. The rules, the public keys, the tests and this code are those of
the target branch, and a pull request with a card may not change any of them (DAT-019). It is only
read, never run.

PLACE     Cards, results and log exist only on release branches, in config/cards/. A pull request
          that changes something there changes nothing else but config/books/flight_settings.json.
KEEP      No card and no result is ever changed or removed, and a withdrawal is final.
CARD      A new card is exactly what its settings book gives, and is ready (DAT-017). None
          comes while the payload exceeds a limit of the carrier or facility (HAR-016), or while a
          fixed value is missing or not settled (DAT-011).
RESULT    A new result is signed with a key of today and belongs to a card that is there.
LOG       The log names only cards that are there. A new card cannot arrive withdrawn.
ORBIT     Nothing changes the software once it is in orbit.

It cannot tell whether the hardware tests were good enough, or whether the payload in the result was
a real one. The signature says that the owner was there.
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING

# The workflow of the guard installs no package of ours. These parts need only Python itself.
sys.path.append(str(Path(__file__).resolve().parents[2] / "packages/common/src"))
sys.path.append(str(Path(__file__).resolve().parents[2] / "packages/ground/src"))

from pact.common.contracts.configuration import read_flight_settings
from pact.common.settings_file import CardPurpose, make_card
from pact.ground.evidence import read_result
from pact.ground.readiness import (
    CARDS,
    LOG,
    RULES,
    card_path,
    fixed_problems,
    obstacles,
    open_conflicts,
    read_log,
    read_rules,
    result_problems,
)
from pact.ground.software import expected_software

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

RELEASES = "release/"
BOOK = "config/books/flight_settings.json"
CARD = re.compile(rf"{CARDS}flight-[0-9a-f]{{8}}\.json")
RESULT = re.compile(rf"{CARDS}[0-9a-f]{{8}}-[0-9a-f]{{8}}\.json")
SIGNATURE = ".sig"

type Contents = Mapping[str, bytes]


def is_there(digest: str, files: Contents) -> bool:
    """Tell whether the card with this digest is in config/cards/."""
    return hashlib.sha256(files.get(card_path(digest), b"")).hexdigest() == digest


def card_refusals(path: str, files: Contents) -> Iterator[str]:
    """Say why a new card may not be added."""
    try:
        made = make_card(files.get(BOOK, b""), read_flight_settings, CardPurpose.FLIGHT)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        yield f"{path}: {BOOK} gives no flight card: {error}"
        return
    if made != files[path]:
        yield f"{path}: is not what {BOOK} gives; run `uv run pact-card --flight`"
        return
    yield from (f"{path}: {said}" for said in obstacles(files[path], files))
    yield from (f"{path}: {said}" for said in open_conflicts(files))
    yield from (f"{path}: {said}" for said in fixed_problems(files))


def result_refusals(path: str, files: Contents) -> Iterator[str]:
    """Say why a new result may not be added. It need not show that its card is ready."""
    if problems := result_problems(path, files):
        yield from (f"{path}: {said}" for said in problems)
    elif not is_there(read_result(files[path]).card, files):
        yield f"{path}: its card is not in {CARDS}"


def log_refusals(base: Contents, files: Contents) -> Iterator[str]:
    """Say what is wrong with the log."""
    old, new = read_log(base.get(LOG, b"")), read_log(files.get(LOG, b""))
    kept = len(old.withdrawn)
    if new.withdrawn[:kept] != old.withdrawn:
        yield f"{LOG}: a withdrawal is final, so its entry stays as it is"
    for entry in new.withdrawn[kept:]:
        if not is_there(entry.card, base):
            yield f"{LOG}: {entry.card[:8]} is withdrawn, but was no card before"
    for card in {entry.card: None for entry in new.used if entry not in old.used}:
        if not is_there(card, files):
            yield f"{LOG}: {card[:8]} was used, but is not in {CARDS}"


def new_file(path: str, files: Contents) -> Iterator[str]:
    """Say why a new file may not be added."""
    if CARD.fullmatch(path):
        yield from card_refusals(path, files)
    elif RESULT.fullmatch(path):
        yield from result_refusals(path, files)
    elif not (path.endswith(SIGNATURE) and RESULT.fullmatch(path.removesuffix(SIGNATURE))):
        yield f"{path}: this is neither a card, a result nor a signature"
    elif path.removesuffix(SIGNATURE) not in files:
        yield f"{path}: its result is missing"


def merge(tip: Contents, base: Contents, head: Contents) -> tuple[set[str], dict[str, bytes]]:
    """List what a pull request changes, and what the target branch would hold with it."""
    changed = {path for path in base.keys() | head.keys() if base.get(path) != head.get(path)}
    kept = {path: content for path, content in tip.items() if path not in changed}
    return changed, kept | {path: head[path] for path in changed if path in head}


def judge(tip: Contents, base: Contents, head: Contents) -> Iterator[str]:
    """Say why a pull request may not reach a release branch."""
    changed, files = merge(tip, base, head)
    cards = {path for path in changed if path.startswith(CARDS)}
    others = sorted(path for path in changed - cards if path != BOOK)
    if cards and others:
        yield f"what changes {CARDS} may change only that and {BOOK}, not {', '.join(others)}"
        return
    if RULES in tip:
        in_orbit = read_rules(tip[RULES]).software_in_orbit
        if in_orbit not in {"", expected_software(files)}:
            yield "this changes the software, but the payload in orbit keeps its own"
    for path in sorted(cards - {LOG}):
        if path in base:
            yield f"{path}: no card and no result is ever changed or removed"
        else:
            yield from new_file(path, files)
    if LOG in cards:
        yield from log_refusals(base, files)


def refusals(target: str, tip: Contents, base: Contents, head: Contents) -> list[str]:
    """List what no label can accept.

    `target` is the branch into which the pull request would be merged, and `tip` its newest
    version. `base` is the version at which the pull request `head` left it.
    """
    if not target.startswith(RELEASES):
        there = any(path.startswith(CARDS) for path in head)
        return [f"{CARDS} exists only on release branches; copy the other changes"] * there
    try:
        return list(judge(tip, base, head))
    except ValueError as error:
        return [str(error)]


def log_changes(old: str, new: str) -> Iterator[str]:
    """List what the owner has to accept in the log: everything but the next use of a card."""
    try:
        before, after = read_log(old.encode()), read_log(new.encode())
    except ValueError as error:
        yield str(error)
        return
    if after.used[: len(before.used)] != before.used:
        yield "an earlier entry about the use of a card changed"
    if after.withdrawn[: len(before.withdrawn)] != before.withdrawn:
        yield "an earlier withdrawal changed"
    for entry in after.withdrawn[len(before.withdrawn) :]:
        yield f"withdraws `{entry.card}` for good: {entry.why}"
