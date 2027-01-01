"""Judging whether a settings card is ready to fly, always anew and from the evidence (DAT-017).

The guard of a release branch and the upload both ask here, so that they cannot disagree. The folder
config/cards/ exists only on release branches. It holds each flight card, its signed results and a
log. The rules and the public keys lie in tools/, where only the owner accepts a change.
"""

import ast
import datetime as dt
import hashlib
import json
import re
import tomllib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from pact.common.contracts.configuration import FlightSettings, read_flight_settings
from pact.common.settings_file import read_card
from pact.ground.checkout import read_checkout, release_branches
from pact.ground.evidence import (
    DIGEST,
    PARTS,
    TESTS,
    HardwareResult,
    Level,
    bench_digest,
    interchangeable,
    is_signed,
    parts_digest,
    read_result,
    real_parts,
)
from pact.ground.software import expected_software

CARDS = "config/cards/"
LOG = f"{CARDS}log.toml"
RULES = "tools/flight/rules.toml"
SIGNERS = "tools/flight/signers"
FIXED_BOOK = "config/books/fixed_values.json"
FIXED_VALUES = "tools/flight/fixed_values_schema.toml"
ENOUGH = {Level.PIL: (Level.PIL, Level.HIL), Level.HIL: (Level.HIL,)}


@dataclass(frozen=True, slots=True, kw_only=True)
class Rules:
    """What the owner demands of every flight card on this branch.

    Attributes:
        required_level: What the hardware tests have to run on, at least. Never `SIL`.
        software_in_orbit: The digest of the software that can no longer change, or empty before
            launch.
    """

    required_level: Level
    software_in_orbit: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Use:
    """When the payload began to use a card.

    Attributes:
        card: The digest that the payload confirmed.
        commit: The version of the release branch from which the card was sent.
        since: The day in UTC.
    """

    card: str
    commit: str
    since: dt.date


@dataclass(frozen=True, slots=True, kw_only=True)
class Withdrawal:
    """A card that must never be sent again.

    Attributes:
        card: Its digest.
        date: The day in UTC.
        why: What is wrong with it.
    """

    card: str
    date: dt.date
    why: str


@dataclass(frozen=True, slots=True, kw_only=True)
class Log:
    """What became of the cards of one release branch.

    Attributes:
        used: Oldest first. A card can be there several times.
        withdrawn: In the order in which it happened.
    """

    used: tuple[Use, ...]
    withdrawn: tuple[Withdrawal, ...]


def _fits(value: object, pattern: str) -> bool:
    """Tell whether a value from a file is text of a certain form."""
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


def read_rules(data: bytes) -> Rules:
    """Read what the owner demands.

    Args:
        data: The content of tools/flight/rules.toml.

    Returns:
        Each rule once, with a level of `PIL` or `HIL`.

    Raises:
        ValueError: If one is missing, unknown or makes no sense, such as the level `sil`.
    """
    try:
        rules = Rules(**tomllib.loads(data.decode()))
        level = Level(rules.required_level)
    except (TypeError, ValueError) as error:
        raise ValueError(f"the rules for flight cards cannot be read: {error}") from error
    if level not in ENOUGH:
        raise ValueError("a flight card needs tests on real hardware, not at the level `sil`")
    if not _fits(rules.software_in_orbit, f"({DIGEST})?"):
        raise ValueError("`software_in_orbit` has 64 digits from 0 to f, or is empty")
    return Rules(required_level=level, software_in_orbit=rules.software_in_orbit)


def read_log(data: bytes) -> Log:
    """Read which cards were used and which were withdrawn.

    Args:
        data: The content of config/cards/log.toml, or nothing if there is no log yet.

    Returns:
        Every entry, in the order of the file.

    Defaults:
        A log without entries of one kind has none of them. That is how every branch starts.

    Raises:
        ValueError: If an entry has other fields than `Use` or `Withdrawal`, a card is not named by
            its whole digest, a day is not a date, or a withdrawal gives no reason.
    """
    try:
        found = cast("dict[str, list[dict[str, Any]]]", tomllib.loads(data.decode()))
        used = tuple(Use(**entry) for entry in found.pop("used", []))
        withdrawn = tuple(Withdrawal(**entry) for entry in found.pop("withdrawn", []))
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"{LOG} cannot be read: {error}") from error
    if found:
        raise ValueError(f"{LOG} holds only `used` and `withdrawn`")
    if not all(_fits(entry.card, DIGEST) for entry in (*used, *withdrawn)):
        raise ValueError(f"{LOG} has to name each card by its whole digest")
    if not all(type(day) is dt.date for day in (*(u.since for u in used), *_days(withdrawn))):
        raise ValueError(f"{LOG} needs dates such as 2027-03-01, without quotation marks")
    if not all(_fits(entry.commit, "[0-9a-f]{40}") for entry in used):
        raise ValueError(f"{LOG} has to name each commit by its full number")
    if not all(_fits(entry.why, r"(?s).*\S.*") for entry in withdrawn):
        raise ValueError(f"{LOG} has to say why a card was withdrawn")
    return Log(used=used, withdrawn=withdrawn)


def _days(withdrawn: tuple[Withdrawal, ...]) -> Iterator[dt.date]:
    """List the days on which cards were withdrawn."""
    return (entry.date for entry in withdrawn)


def card_path(digest: str) -> str:
    """Say where a flight card has to be.

    Args:
        digest: Its SHA-256 as 64 hexadecimal digits.

    Returns:
        A path such as `config/cards/flight-1a2b3c4d.json`, as `pact-card --flight` names the file.
    """
    return f"{CARDS}flight-{digest[:8]}.json"


def result_path(data: bytes) -> str:
    """Say where a hardware result has to be. Its signature has `.sig` after the same name.

    Args:
        data: The whole result, as `pact-bench` wrote it.

    Returns:
        A path such as `config/cards/1a2b3c4d-5e6f7a8b.json`, with the digests of the card and the
            result.

    Raises:
        ValueError: If this is no result.
    """
    return f"{CARDS}{read_result(data).card[:8]}-{hashlib.sha256(data).hexdigest()[:8]}.json"


def required_tests(repository: Mapping[str, bytes]) -> frozenset[str]:
    """List the hardware tests that a card has to pass.

    Args:
        repository: The content of its files by path. Only tests/acceptance/hardware/ counts.

    Returns:
        Each test by file and name, as `pact-bench` names it.

    Raises:
        ValueError: If there are none, or a file cannot be read.
    """
    try:
        found = frozenset(
            f"{path}::{node.name}"
            for path, content in repository.items()
            if path.startswith(TESTS) and path.endswith(".py")
            for node in ast.parse(content).body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test")
        )
    except SyntaxError as error:
        raise ValueError(f"a hardware test cannot be read: {error}") from error
    if not found:
        raise ValueError(f"there are no tests in {TESTS}")
    return found


def _doubts(
    result: HardwareResult, digest: str, wanted: FlightSettings, repository: Mapping[str, bytes]
) -> Iterator[str]:
    """Say why a genuine result does not show that a card is ready today."""
    allowed = ENOUGH[read_rules(repository[RULES]).required_level]
    if result.card != digest:
        yield "it is about another card"
    if result.level not in allowed:
        yield f"it ran at the level {result.level.upper()}, not {allowed[0].upper()}"
    if result.software != expected_software(repository):
        yield "it ran with other software"
    if result.bench != bench_digest(repository):
        yield "the hardware tests have changed since"
    if result.model != wanted.model.sha256:
        yield "it ran with another model"
    if result.calibration != wanted.calibration.sha256:
        yield "it ran with another calibration"
    parts = real_parts(repository, result.level)
    if result.parts != parts_digest(parts):
        yield "it ran with other parts"
    if unknown := interchangeable(parts):
        yield f"these parts have neither a serial number nor a revision: {', '.join(unknown)}"
    passed = {test for test, good in result.tests.items() if good}
    if missing := sorted((required_tests(repository) | result.tests.keys()) - passed):
        yield f"these tests did not pass: {', '.join(missing)}"


def result_problems(path: str, repository: Mapping[str, bytes]) -> tuple[str, ...]:
    """Say why a file is not a genuine result, whatever it says about its card.

    Args:
        path: Of the result, which exists.
        repository: The content of its files by path, with the public keys of today.

    Returns:
        Each problem in a few words, or nothing.

    Defaults:
        Without a signature or public keys, nobody has signed it, and the answer says so.
    """
    data = repository[path]
    try:
        place = result_path(data)
    except ValueError as error:
        return (str(error),)
    signature = repository.get(path.removesuffix(".json") + ".json.sig", b"")
    found = [f"its name has to be {place}"] if path != place else []
    if not is_signed(data, signature, repository.get(SIGNERS, b"")):
        found.append("no key that is accepted today has signed it")
    return tuple(found)


def open_conflicts(repository: Mapping[str, bytes]) -> tuple[str, ...]:
    """List where the payload exceeds a carrier or facility limit, which stops new flight cards.

    Args:
        repository: The content of its files by path. Only hardware/payload.toml counts.

    Returns:
        Each fact with the open decision about it (HAR-016). The check `hardware` makes sure that a
        fact names one exactly while it exceeds its limit.

    Raises:
        ValueError: If the record is missing or cannot be read.
    """
    try:
        record = tomllib.loads(repository[PARTS].decode())
    except (KeyError, ValueError) as error:
        raise ValueError(f"{PARTS} is missing or cannot be read: {error}") from error
    return tuple(
        f"{part}.{name} exceeds a limit of the carrier or facility ({fact['conflict']})"
        for part, facts in record.items()
        for name, fact in facts.items()
        if isinstance(fact, dict) and "conflict" in fact
    )


def fixed_problems(repository: Mapping[str, bytes]) -> tuple[str, ...]:
    """List the fixed values that are not settled yet, which stops new flight cards.

    Args:
        repository: The content of its files by path. Only config/books/fixed_values.json counts,
            and tools/flight/fixed_values_schema.toml, which lists the values that have to be there.

    Returns:
        Each value that is missing or not settled, in the order of the alphabet. If there is no
        config/books/fixed_values.json, only that.

    Defaults:
        A value that is missing in the book counts as not settled, and the answer says so.

    Raises:
        ValueError: If the list is missing, or one of the two files cannot be read.
    """
    if FIXED_BOOK not in repository:
        return (f"there is no {FIXED_BOOK}",)
    try:
        wanted = tomllib.loads(repository[FIXED_VALUES].decode())
        book = json.loads(repository[FIXED_BOOK])
        names = {(group, name) for file in (wanted, book) for group in file for name in file[group]}
        states = {
            f"{group}.{name}": book.get(group, {}).get(name, {"status": "missing"})["status"]
            for group, name in names
        }
    except (AttributeError, LookupError, TypeError, ValueError) as error:
        raise ValueError(f"{FIXED_BOOK} or its list cannot be read: {error}") from error
    return tuple(
        f"the fixed value {name} is {state}, not settled"
        for name, state in sorted(states.items())
        if state != "settled"
    )


def obstacles(card: bytes, repository: Mapping[str, bytes]) -> tuple[str, ...]:
    """Say what keeps a card from flying with this version of the repository.

    Args:
        card: The whole card.
        repository: The content of its files by path.

    Returns:
        Each obstacle in a few words. Nothing if the card is ready: it is a flight card in
        config/cards/, nobody withdrew it, and one signed result fits it and the software, tests,
        parts, level and keys of this version. Older results that no longer fit do no harm.

    Defaults:
        Without a log, no card was withdrawn.

    Raises:
        ValueError: If the rules, the log, a hardware test, the record of the hardware or uv.lock
            cannot be read.
    """
    digest = hashlib.sha256(card).hexdigest()
    if repository.get(card_path(digest)) != card:
        return (f"it is not in {card_path(digest)}",)
    if digest in {entry.card for entry in read_log(repository.get(LOG, b"")).withdrawn}:
        return ("it was withdrawn",)
    if RULES not in repository:
        raise ValueError(f"there is no {RULES}")
    in_orbit = read_rules(repository[RULES]).software_in_orbit
    if in_orbit not in {"", expected_software(repository)}:
        return ("this is not the software in orbit",)
    try:
        wanted = read_card(card, read_flight_settings, allow_test=False)
    except ValueError as error:
        return (str(error),)
    start = f"{CARDS}{digest[:8]}-"
    paths = sorted(p for p in repository if p.startswith(start) and p.endswith(".json"))
    found: list[str] = []
    for path in paths:
        problems = result_problems(path, repository)
        if not problems:
            result = read_result(repository[path])
            problems = tuple(_doubts(result, digest, wanted, repository))
        if not problems:
            return ()
        found += [f"{path}: {problem}" for problem in problems]
    return tuple(found) or ("it has no hardware result",)


def card_to_send(root: Path, digest: str, software: str) -> bytes:
    """Take a card from the repository just before it is sent, and judge it once more (DAT-022).

    Args:
        root: The repository, right after `git fetch`, at the newest commit of a release branch.
        digest: The whole SHA-256 of the card, as the owner approved it.
        software: The digest that the payload reported last for its own software.

    Returns:
        The card, ready to be sent as it is.

    Raises:
        ValueError: If the card is missing or not ready, the payload has other software, or this is
            not the newest version of a release branch, without changes. Also if the payload exceeds
            a limit of the carrier or facility, or a fixed value is not settled, unless the payload
            has used this card before. The text says which.

    Defaults:
        Without a log, the payload has not used any card yet.
    """
    checkout = read_checkout(root)
    if not release_branches(root):
        raise ValueError("this is not the newest version of a release branch")
    if card_path(digest) not in checkout.files:
        raise ValueError(f"there is no {card_path(digest)}")
    card = checkout.files[card_path(digest)]
    if hashlib.sha256(card).hexdigest() != digest:
        raise ValueError(f"{card_path(digest)} has another digest")
    if expected_software(checkout.files) != software:
        raise ValueError("the payload has other software than this release")
    if found := obstacles(card, checkout.files):
        raise ValueError(f"the card is not ready: {'; '.join(found)}")
    used = {entry.card for entry in read_log(checkout.files.get(LOG, b"")).used}
    reasons = (*open_conflicts(checkout.files), *fixed_problems(checkout.files))
    if digest not in used and reasons:
        raise ValueError(f"no new card may be sent: {'; '.join(reasons)}")
    return card
