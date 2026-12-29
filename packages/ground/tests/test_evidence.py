"""Unit tests for pact.ground.evidence, with the real ssh-keygen."""

import json
import re
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pact.ground.evidence import (
    PARTS,
    PURPOSE,
    HardwareResult,
    Level,
    bench_digest,
    interchangeable,
    is_signed,
    parts_digest,
    read_result,
    real_parts,
    write_result,
)

DIGESTS = st.from_regex("[0-9a-f]{64}", fullmatch=True)
LOADED = DIGESTS | st.just("")
RESULTS = st.builds(
    HardwareResult,
    level=st.sampled_from(Level),
    date=st.text(),
    commit=st.text(),
    card=DIGESTS,
    software=DIGESTS,
    system=st.text(),
    model=LOADED,
    calibration=LOADED,
    parts=LOADED,
    bench=DIGESTS,
    report=DIGESTS,
    tests=st.dictionaries(st.text(), st.booleans(), min_size=1),
)
RESULT = HardwareResult(
    level=Level.HIL,
    date="2027-03-01",
    commit="1" * 40,
    card="a" * 64,
    software="b" * 64,
    system="Linux",
    model="c" * 64,
    calibration="",
    parts="",
    bench="d" * 64,
    report="e" * 64,
    tests={"test_a.py::test_a": True},
)


def edited(**fields: object) -> bytes:
    written = json.loads(write_result(RESULT)) | fields
    return (json.dumps(written, indent=2, sort_keys=True) + "\n").encode()


@given(result=RESULTS)
def test_a_result_can_be_read_again(result: HardwareResult) -> None:
    assert read_result(write_result(result)) == result


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"[]",
        b"{}",
        b"[" * 100_000,
        b"\xff",
        edited(level="moon"),
        edited(more=1),
        edited(date=1),
        edited(system=None),
        write_result(RESULT) + b"\n",
        write_result(RESULT).replace(b'"date"', b'"date": "2027-01-01",\n  "date"'),
    ],
)
def test_what_nobody_would_write_is_refused(data: bytes) -> None:
    with pytest.raises(ValueError, match="this is not a hardware result"):
        read_result(data)


@pytest.mark.parametrize(
    "name", ["card", "software", "model", "calibration", "parts", "bench", "report"]
)
@pytest.mark.parametrize("digest", ["a" * 63, "A" * 64, "a" * 64 + "\n"])
def test_a_digest_is_complete(name: str, digest: str) -> None:
    with pytest.raises(ValueError, match="64 digits"):
        read_result(edited(**{name: digest}))


@pytest.mark.parametrize("name", ["card", "software", "bench", "report"])
def test_only_what_was_not_loaded_may_be_empty(name: str) -> None:
    assert read_result(edited(model="", calibration="", parts="")).model == ""
    with pytest.raises(ValueError, match="64 digits"):
        read_result(edited(**{name: ""}))


@pytest.mark.parametrize("tests", [{}, {"a": 1}, {"a": "yes"}, {"a": None}])
def test_every_test_says_whether_it_passed(tests: object) -> None:
    with pytest.raises(ValueError, match="every test"):
        read_result(edited(tests=tests))


@given(content=st.binary())
def test_everything_that_judges_the_payload_counts(content: bytes) -> None:
    own = "tests/acceptance/hardware/test_a.py"
    ground = "packages/ground/src/pact/ground/"
    files = {own: b"a\n", "packages/bench/src/a.py": b"", f"{ground}evidence.py": b""}
    digest = bench_digest(files)
    assert re.fullmatch("[0-9a-f]{64}", digest)
    others = ("packages/flight/src/a.py", f"{ground}session.py")
    assert bench_digest(files | dict.fromkeys(others, content)) == digest
    assert bench_digest(files | {own: b"a\r\n"}) == digest
    assert len({bench_digest(files | {path: b"x" + content}) for path in files} | {digest}) == 4


STAGE = '[stage]\nmodel = "A"\nserial = "7"\nin_tests = ["hil"]\n[stage.mass]\nvalue = 1\n'
SPARE = '[spare]\nmodel = "B"\nrevision = "C"\nin_tests = ["pil"]\n[box]\nmodel = "D"\n'


def record(text: str = STAGE + SPARE) -> dict[str, bytes]:
    return {PARTS: text.encode()}


def test_each_level_has_its_own_parts() -> None:
    assert real_parts(record(), Level.HIL) == {"stage": {"model": "A", "serial": "7"}}
    assert real_parts(record(), Level.PIL) == {"spare": {"model": "B", "revision": "C"}}
    assert real_parts({}, Level.SIL) == {}
    assert parts_digest({}) == ""


@pytest.mark.parametrize(
    ("files", "said"),
    [
        ({}, "missing or cannot be read"),
        (record("["), "missing or cannot be read"),
        ({PARTS: b"\xff"}, "missing or cannot be read"),
        (record(SPARE), "lists no part for tests at the level HIL"),
    ],
)
def test_tests_on_real_parts_need_a_record_of_them(files: dict[str, bytes], said: str) -> None:
    with pytest.raises(ValueError, match=said):
        real_parts(files, Level.HIL)


@pytest.mark.parametrize(
    ("old", "new", "same"),
    [
        ('"A"', '"B"', False),
        ('"7"', '"8"', False),
        ('serial = "7"', 'serial = "7"\nrevision = "2"', False),
        ("[stage]", "[table]", False),
        ("[stage.mass]", "[stage.weight]", True),
        ("value = 1", "value = 2", True),
        ("[spare]", "[other]", True),
    ],
)
def test_the_digest_tells_parts_apart_and_ignores_their_facts(
    old: str, new: str, *, same: bool
) -> None:
    changed = (STAGE + SPARE).replace(old, new)
    before, after = (real_parts(record(x), Level.HIL) for x in (STAGE + SPARE, changed))
    assert re.fullmatch("[0-9a-f]{64}", parts_digest(before))
    assert (parts_digest(before) == parts_digest(after)) == same


NAMES = st.from_regex("[a-z]{1,8}", fullmatch=True)
IDENTITIES = st.dictionaries(st.sampled_from(["model", "serial", "revision"]), NAMES)


@given(
    parts=st.dictionaries(NAMES, IDENTITIES, min_size=1),
    level=st.sampled_from([Level.PIL, Level.HIL]),
)
def test_the_parts_of_a_level_are_read_as_written(
    parts: dict[str, dict[str, str]], level: Level
) -> None:
    lines = [
        f"[{name}]\non_hand = 1\nin_tests = ['{level}']\n"
        + "".join(f"{key} = '{value}'\n" for key, value in part.items())
        for name, part in parts.items()
    ]
    assert real_parts(record("".join(lines)), level) == parts


@given(
    first=st.dictionaries(NAMES, IDENTITIES, min_size=1),
    second=st.dictionaries(NAMES, IDENTITIES, min_size=1),
)
def test_only_the_same_parts_have_the_same_digest(
    first: dict[str, dict[str, str]], second: dict[str, dict[str, str]]
) -> None:
    turned = dict(reversed(first.items()))
    assert re.fullmatch("[0-9a-f]{64}", parts_digest(first))
    assert parts_digest(turned) == parts_digest(first)
    assert (parts_digest(first) == parts_digest(second)) == (first == second)


@given(st.dictionaries(st.text(), st.sets(st.sampled_from(["model", "serial", "revision"]))))
def test_only_a_serial_number_or_revision_identifies_a_part(parts: dict[str, set[str]]) -> None:
    given_parts = {name: dict.fromkeys(keys, "x") for name, keys in parts.items()}
    expected = sorted(name for name, keys in parts.items() if keys <= {"model"})
    assert list(interchangeable(given_parts)) == expected


@pytest.fixture(scope="module")
def keys(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("keys")
    for name in ("own", "other"):
        path = str(folder / name)
        subprocess.check_call(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", path])
    return folder


def sign(keys: Path, data: bytes, name: str = "own", purpose: str = PURPOSE) -> bytes:
    command = ["ssh-keygen", "-Y", "sign", "-f", str(keys / name), "-n", purpose]
    return subprocess.run(command, input=data, check=True, capture_output=True).stdout


def line(keys: Path, name: str, signer: str = "pact-bench") -> bytes:
    return f"{signer} ".encode() + (keys / f"{name}.pub").read_bytes()


@settings(deadline=None, max_examples=15)
@given(data=st.binary(), more=st.binary(min_size=1))
def test_a_signature_covers_exact_bytes(keys: Path, data: bytes, more: bytes) -> None:
    signature, signers = sign(keys, data), line(keys, "other") + line(keys, "own")
    assert is_signed(data, signature, signers)
    assert not is_signed(data + more, signature, signers)


def test_a_check_says_nothing_and_needs_its_program(
    keys: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    signature = sign(keys, b"a")
    assert is_signed(b"a", signature, line(keys, "own"))
    assert capfd.readouterr() == ("", "")
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=FileNotFoundError("ssh-keygen")))
    with pytest.raises(OSError, match="ssh-keygen"):
        is_signed(b"a", signature, line(keys, "own"))


def test_only_an_accepted_key_with_this_purpose_counts(keys: Path) -> None:
    own = line(keys, "own")
    assert not is_signed(b"a", sign(keys, b"a", "other"), own)
    assert not is_signed(b"a", sign(keys, b"a", purpose="file"), own)
    assert not is_signed(b"a", sign(keys, b"a"), line(keys, "own", "somebody"))
    assert not is_signed(b"a", sign(keys, b"a"), b"")
    assert not is_signed(b"a", b"", own)
