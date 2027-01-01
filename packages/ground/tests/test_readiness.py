"""Unit tests for pact.ground.readiness, with real signatures and a small repository."""

import dataclasses
import datetime as dt
import hashlib
import json
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pact.common.contracts.configuration import read_flight_settings
from pact.common.settings_file import CardPurpose, make_card, read_card
from pact.common.software import LIBRARIES
from pact.ground.evidence import (
    PARTS,
    PURPOSE,
    HardwareResult,
    Level,
    bench_digest,
    parts_digest,
    real_parts,
    write_result,
)
from pact.ground.readiness import (
    FIXED_BOOK,
    FIXED_VALUES,
    LOG,
    RULES,
    SIGNERS,
    Log,
    Rules,
    Use,
    Withdrawal,
    card_path,
    card_to_send,
    fixed_problems,
    obstacles,
    open_conflicts,
    read_log,
    read_rules,
    required_tests,
    result_path,
    result_problems,
)
from pact.ground.software import expected_software

ROOT = Path(__file__).parents[3]
TEST = "tests/acceptance/hardware/test_a.py"
SOURCE = "packages/flight/src/pact/flight/a.py"
DIGESTS = st.from_regex("[0-9a-f]{64}", fullmatch=True)
COMMIT = "1" * 40
STAGE = b'[stage]\nmodel = "A"\nserial = "7"\nin_tests = ["hil", "pil"]\n'
WANTED = b'[gimbal]\nrate = "RadiansPerSecond"\n'
TOO_WIDE = STAGE + b'[stage.width]\nvalue = 9\nconflict = "HAR-017"\n'


def settle(entry: dict[str, object]) -> dict[str, object]:
    """Pretend that somebody settled a setting."""
    if "status" not in entry:
        return entry
    value = entry["bench_value"] if entry["value"] is None else entry["value"]
    return entry | {"status": "settled", "value": value}


BOOK = json.dumps(
    json.loads((ROOT / "config/books/flight_settings.json").read_bytes(), object_hook=settle)
).encode()
CARD = make_card(BOOK, read_flight_settings, CardPurpose.FLIGHT)
DIGEST = hashlib.sha256(CARD).hexdigest()
RECORD = read_card(CARD, read_flight_settings, allow_test=False)


def fixed(status: str = "settled") -> bytes:
    """A fixed book with one value."""
    return json.dumps({"gimbal": {"rate": {"value": 1, "status": status}}}).encode()


def rules(level: str = "hil", software: str = "") -> bytes:
    return f'required_level = "{level}"\nsoftware_in_orbit = "{software}"\n'.encode()


@pytest.fixture(scope="module")
def key(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("keys") / "own"
    subprocess.check_call(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(path)])
    return path


class Release:
    """The files of a release branch, with a card that is not tested yet."""

    def __init__(self, key: Path) -> None:
        self.key = key
        lock = "".join(f'[[package]]\nname = "{n}"\nversion = "1"\n' for n in LIBRARIES)
        self.files = {
            SOURCE: b"a = 1\n",
            "uv.lock": lock.encode(),
            TEST: b"LIMIT = 1\ndef helper(): ...\ndef test_a(): ...\ndef test_b(): ...\n",
            RULES: rules(),
            SIGNERS: b"pact-bench " + key.with_suffix(".pub").read_bytes(),
            card_path(DIGEST): CARD,
            PARTS: STAGE,
            FIXED_BOOK: fixed(),
            FIXED_VALUES: WANTED,
        }
        self.result = HardwareResult(
            level=Level.HIL,
            date="2027-03-01",
            commit=COMMIT,
            card=DIGEST,
            software=expected_software(self.files),
            system="Linux",
            model=RECORD.model.sha256,
            calibration=RECORD.calibration.sha256,
            parts=parts_digest(real_parts(self.files, Level.HIL)),
            bench=bench_digest(self.files),
            report="e" * 64,
            tests={f"{TEST}::test_a": True, f"{TEST}::test_b": True},
        )

    def add(self, **fields: object) -> str:
        """Sign a result that differs from a good one, and return its path."""
        written = dataclasses.asdict(self.result) | fields
        data = (json.dumps(written, indent=2, sort_keys=True) + "\n").encode()
        command = ["ssh-keygen", "-Y", "sign", "-f", str(self.key), "-n", PURPOSE]
        signed = subprocess.run(command, input=data, check=True, capture_output=True).stdout
        path = f"config/cards/{DIGEST[:8]}-{hashlib.sha256(data).hexdigest()[:8]}.json"
        self.files |= {path: data, f"{path}.sig": signed}
        return path


@pytest.fixture
def release(key: Path) -> Release:
    return Release(key)


@given(level=st.sampled_from(["pil", "hil"]), software=DIGESTS | st.just(""))
def test_rules_are_read_as_written(level: str, software: str) -> None:
    expected = Rules(required_level=Level(level), software_in_orbit=software)
    assert read_rules(rules(level, software)) == expected


@pytest.mark.parametrize(
    ("data", "said"),
    [
        (b"", "cannot be read"),
        (b"\xff", "cannot be read"),
        (rules() + b"more = 1\n", "cannot be read"),
        (rules("moon"), "cannot be read"),
        (rules("sil"), "real hardware"),
        (rules(software="abc"), "64 digits"),
        (b'required_level = "hil"\nsoftware_in_orbit = 1\n', "64 digits"),
    ],
)
def test_rules_that_make_no_sense_are_refused(data: bytes, said: str) -> None:
    with pytest.raises(ValueError, match=said):
        read_rules(data)


def used(card: object = DIGEST, commit: object = COMMIT, since: str = "2027-03-01") -> str:
    return f"[[used]]\ncard = {card!r}\ncommit = {commit!r}\nsince = {since}\n"


def withdrawn(card: object = DIGEST, date: str = "2027-03-02", why: object = "it shook") -> str:
    return f"[[withdrawn]]\ncard = {card!r}\ndate = {date}\nwhy = {why!r}\n"


@given(first=DIGESTS, second=DIGESTS, day=st.dates())
def test_a_log_is_read_in_its_order(first: str, second: str, day: dt.date) -> None:
    data = used(first, since=day.isoformat()) + used(second) + withdrawn(first)
    assert read_log(data.encode()) == Log(
        used=(
            Use(card=first, commit=COMMIT, since=day),
            Use(card=second, commit=COMMIT, since=dt.date(2027, 3, 1)),
        ),
        withdrawn=(Withdrawal(card=first, date=dt.date(2027, 3, 2), why="it shook"),),
    )


def test_a_branch_can_start_without_a_log() -> None:
    assert read_log(b"") == Log(used=(), withdrawn=())


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("[", "cannot be read"),
        ("used = 1", "cannot be read"),
        ("used = [1]", "cannot be read"),
        ("[[used]]\ncard = 'a'\n", "cannot be read"),
        ("[[lost]]\ncard = 'a'\n", "holds only"),
        (used(card=DIGEST[:8]), "whole digest"),
        (used(card=1), "whole digest"),
        (withdrawn(card=DIGEST[:8]), "whole digest"),
        (used(commit="1" * 8), "full number"),
        (used(since="'2027-03-01'"), "needs dates"),
        (withdrawn(date="2027-03-01T10:00:00"), "needs dates"),
        (withdrawn(why=" "), "has to say why"),
        (withdrawn(why=1), "has to say why"),
        (used(commit=1), "full number"),
    ],
)
def test_a_careless_log_is_refused(text: str, said: str) -> None:
    with pytest.raises(ValueError, match=said):
        read_log(text.encode())


@given(digest=DIGESTS)
def test_a_card_has_the_name_that_pact_card_gives_it(digest: str) -> None:
    assert card_path(digest) == f"config/cards/flight-{digest[:8]}.json"


@given(system=st.text())
def test_a_result_is_named_after_its_card_and_content(system: str) -> None:
    tests = {"a": True}
    digests = dict.fromkeys(
        ("software", "model", "calibration", "parts", "bench", "report"), "b" * 64
    )
    data = write_result(
        HardwareResult(
            **digests,
            level=Level.PIL,
            date="",
            commit="",
            card=DIGEST,
            system=system,
            tests=tests,
        )
    )
    own = hashlib.sha256(data).hexdigest()[:8]
    assert result_path(data) == f"config/cards/{DIGEST[:8]}-{own}.json"
    with pytest.raises(ValueError, match="not a hardware result"):
        result_path(data[1:])


@given(names=st.sets(st.sampled_from(["test_a", "test_b", "helper"]), min_size=1))
def test_every_function_that_is_a_test_is_required(names: set[str]) -> None:
    source = "".join(f"def {name}(): ...\n" for name in sorted(names)).encode()
    files = {TEST: source, "tests/acceptance/hardware/a.txt": b"(", "tests/test_c.py": b"("}
    tests = names - {"helper"}
    if tests:
        assert required_tests(files) == {f"{TEST}::{name}" for name in tests}
    else:
        with pytest.raises(ValueError, match="there are no tests"):
            required_tests(files)


def test_a_damaged_hardware_test_is_refused() -> None:
    with pytest.raises(ValueError, match="cannot be read"):
        required_tests({TEST: b"def"})


@settings(deadline=None, max_examples=15)
@given(more=st.binary(min_size=1))
def test_only_exact_signed_bytes_under_their_name_are_a_result(key: Path, more: bytes) -> None:
    release = Release(key)
    path = release.add()
    assert result_problems(path, release.files) == ()
    unsigned = "no key that is accepted today has signed it"
    without = {name: data for name, data in release.files.items() if name != SIGNERS}
    assert result_problems(path, without) == (unsigned,)
    signature = f"{path}.sig"
    assert result_problems(path, release.files | {signature: more}) == (unsigned,)
    del release.files[signature]
    assert result_problems(path, release.files) == (unsigned,)
    (problem,) = result_problems(path, release.files | {path: release.files[path] + more})
    assert "not a hardware result" in problem


def test_a_result_needs_its_own_name(release: Release) -> None:
    path = release.add()
    other = "config/cards/other.json"
    moved = release.files | {
        other: release.files[path],
        f"{other}.sig": release.files[f"{path}.sig"],
    }
    assert result_problems(other, moved) == (f"its name has to be {path}",)


@settings(deadline=None, max_examples=20)
@given(required=st.sampled_from(["pil", "hil"]), levels=st.sets(st.sampled_from(Level)))
def test_a_card_is_ready_with_one_result_at_a_high_enough_level(
    key: Path, required: str, levels: set[Level]
) -> None:
    release = Release(key)
    release.files[RULES] = rules(required)
    for level in levels:
        parts = "" if level is Level.SIL else release.result.parts
        release.add(level=level, parts=parts)
    enough = {"pil": {Level.PIL, Level.HIL}, "hil": {Level.HIL}}[required]
    found = obstacles(CARD, release.files)
    assert (not found) == bool(levels & enough)
    if not levels:
        assert found == ("it has no hardware result",)
    elif found:
        assert len(found) == len(levels)
        assert all(text.endswith(f", not {required.upper()}") for text in found)


@pytest.mark.parametrize(
    ("fields", "said"),
    [
        ({"card": DIGEST[:8] + "0" * 56}, "it is about another card"),
        ({"level": Level.SIL, "parts": ""}, "it ran at the level SIL, not HIL"),
        ({"parts": ""}, "it ran with other parts"),
        ({"parts": "2" * 64}, "it ran with other parts"),
        ({"software": "0" * 64}, "it ran with other software"),
        ({"bench": "0" * 64}, "the hardware tests have changed since"),
        ({"model": ""}, "it ran with another model"),
        ({"calibration": "1" * 64}, "it ran with another calibration"),
        ({"tests": {f"{TEST}::test_a": True}}, f"these tests did not pass: {TEST}::test_b"),
        (
            {"tests": {f"{TEST}::test_a": True, f"{TEST}::test_b": True, "c": False}},
            "these tests did not pass: c",
        ),
    ],
)
def test_a_result_has_to_fit_in_every_way(
    release: Release, fields: dict[str, object], said: str
) -> None:
    path = release.add(**fields)
    assert obstacles(CARD, release.files) == (f"{path}: {said}",)
    release.add()
    assert obstacles(CARD, release.files) == ()


def change(path: str, data: bytes) -> Callable[[Release], None]:
    return lambda release: release.files.update({path: data})


@pytest.mark.parametrize(
    ("later", "said"),
    [
        (change(SOURCE, b"a = 2\n"), "it ran with other software"),
        (change(TEST, b"def test_a(): assert 1\n"), "the hardware tests have changed since"),
        (change(PARTS, STAGE.replace(b"7", b"8")), "it ran with other parts"),
        (change(SIGNERS, b""), "no key that is accepted today has signed it"),
        (change(card_path(DIGEST), b""), "it is not in config/cards/flight-"),
        (change(LOG, withdrawn().encode()), "it was withdrawn"),
        (change(RULES, rules(software="0" * 64)), "this is not the software in orbit"),
    ],
)
def test_a_card_is_judged_anew(
    release: Release, later: Callable[[Release], None], said: str
) -> None:
    release.add()
    release.files[LOG] = withdrawn("0" * 64).encode()
    assert obstacles(CARD, release.files) == ()
    later(release)
    assert any(said in text for text in obstacles(CARD, release.files))


def test_the_software_in_orbit_can_get_new_cards(release: Release) -> None:
    release.add()
    release.files[RULES] = rules(software=release.result.software)
    assert obstacles(CARD, release.files) == ()


def test_parts_that_nobody_can_tell_apart_prove_nothing(release: Release) -> None:
    release.files[PARTS] = STAGE.replace(b'serial = "7"\n', b"")
    path = release.add(parts=parts_digest(real_parts(release.files, Level.HIL)))
    said = "these parts have neither a serial number nor a revision: stage"
    assert obstacles(CARD, release.files) == (f"{path}: {said}",)


def test_an_open_conflict_is_named_with_its_decision() -> None:
    assert open_conflicts({PARTS: STAGE}) == ()
    said = "stage.width exceeds a limit of the carrier or facility (HAR-017)"
    assert open_conflicts({PARTS: TOO_WIDE}) == (said,)


@given(
    facts=st.dictionaries(
        st.from_regex("[a-z]{1,8}", fullmatch=True), st.none() | st.integers(100, 999)
    )
)
def test_every_open_conflict_is_listed(facts: dict[str, int | None]) -> None:
    lines = [
        f"[stage.{name}]\nvalue = 1\n" + ("" if number is None else f"conflict = 'HAR-{number}'\n")
        for name, number in facts.items()
    ]
    expected = tuple(
        f"stage.{name} exceeds a limit of the carrier or facility (HAR-{number})"
        for name, number in facts.items()
        if number is not None
    )
    text = "[stage]\nmodel = 'A'\n" + "".join(lines)
    assert open_conflicts({PARTS: text.encode()}) == expected


@pytest.mark.parametrize("files", [{}, {PARTS: b"["}, {PARTS: b"\xff"}])
def test_conflicts_need_a_record(files: dict[str, bytes]) -> None:
    with pytest.raises(ValueError, match="missing or cannot be read"):
        open_conflicts(files)


@given(states=st.dictionaries(st.sampled_from("abcde"), st.sampled_from(["open", "settled"])))
def test_every_fixed_value_has_to_be_there_and_settled(states: dict[str, str]) -> None:
    book = json.dumps({"x": {name: {"status": state} for name, state in states.items()}})
    files = {FIXED_BOOK: book.encode(), FIXED_VALUES: b'[x]\na = "int"\nb = "int"\n'}
    expected = {"a": "missing", "b": "missing"} | states
    assert fixed_problems(files) == tuple(
        f"the fixed value x.{name} is {state}, not settled"
        for name, state in sorted(expected.items())
        if state != "settled"
    )


@pytest.mark.parametrize(
    ("book", "wanted"),
    [(b"{", WANTED), (b"[1]", WANTED), (b'{"x": {"a": 1}}', WANTED), (b"{}", b"["), (b"{}", b"")],
)
def test_a_fixed_book_that_cannot_be_read_is_refused(book: bytes, wanted: bytes) -> None:
    files = {FIXED_BOOK: book} | ({FIXED_VALUES: wanted} if wanted else {})
    with pytest.raises(ValueError, match="cannot be read"):
        fixed_problems(files)


def test_a_missing_fixed_book_is_a_problem() -> None:
    assert fixed_problems({}) == ("there is no config/books/fixed_values.json",)


def test_a_test_card_is_never_ready(release: Release) -> None:
    card = make_card(BOOK, read_flight_settings, CardPurpose.TEST)
    release.files[card_path(hashlib.sha256(card).hexdigest())] = card
    assert obstacles(card, release.files) == ("this is not a flight card",)


def test_nothing_is_ready_without_rules(release: Release) -> None:
    release.add()
    del release.files[RULES]
    with pytest.raises(ValueError, match=r"there is no tools/flight/rules\.toml"):
        obstacles(CARD, release.files)


def git(root: Path, *arguments: str) -> None:
    options = ["-c", "user.name=x", "-c", "user.email=x@example.org", "-c", "core.autocrlf=false"]
    subprocess.check_call(["git", "-C", str(root), *options, *arguments])


def save(root: Path, files: dict[str, bytes]) -> None:
    for path, data in files.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes(data)
    git(root, "init", "--quiet")
    git(root, "add", "-A")
    git(root, "commit", "--quiet", "--message", "x")


@settings(deadline=None, max_examples=12)
@given(tested=st.booleans(), other=st.booleans(), number=st.integers(0, 99))
def test_only_a_ready_card_for_this_software_is_sent(
    key: Path, *, tested: bool, other: bool, number: int
) -> None:
    release = Release(key)
    if tested:
        release.add()
    software = "0" * 64 if other else release.result.software
    with tempfile.TemporaryDirectory() as place:
        root = Path(place)
        save(root, release.files)
        with pytest.raises(ValueError, match="not the newest version of a release branch"):
            card_to_send(root, DIGEST, software)
        git(root, "update-ref", f"refs/remotes/origin/release/1.{number}", "HEAD")
        if other or not tested:
            said = "other software" if other else "not ready: it has no hardware result"
            with pytest.raises(ValueError, match=said):
                card_to_send(root, DIGEST, software)
        else:
            assert card_to_send(root, DIGEST, software) == CARD
            for digest, said in ((DIGEST[:8] + "0" * 56, "another digest"), ("0" * 64, "there is")):
                with pytest.raises(ValueError, match=said):
                    card_to_send(root, digest, software)


@pytest.mark.parametrize(
    ("changed", "said"),
    [
        ({PARTS: TOO_WIDE}, r"stage\.width exceeds"),
        ({FIXED_BOOK: fixed("provisional")}, r"the fixed value gimbal\.rate is provisional"),
    ],
)
@pytest.mark.parametrize("flown", [False, True])
def test_an_open_matter_stops_only_a_card_that_never_flew(
    release: Release, tmp_path: Path, changed: dict[str, bytes], said: str, *, flown: bool
) -> None:
    release.add()
    release.files |= changed
    release.files[LOG] = used(DIGEST if flown else "0" * 64).encode()
    save(tmp_path, release.files)
    git(tmp_path, "update-ref", "refs/remotes/origin/release/1.0", "HEAD")
    if flown:
        assert card_to_send(tmp_path, DIGEST, release.result.software) == CARD
    else:
        with pytest.raises(ValueError, match=f"no new card may be sent: {said}"):
            card_to_send(tmp_path, DIGEST, release.result.software)
