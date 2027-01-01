"""Unit tests for pact.bench.bench_run, with the real hardware tests and the stand-in."""

import ast
import hashlib
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from unittest.mock import Mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pact.bench import bench_run
from pact.bench.bench_run import run_tests
from pact.bench.payloads import Loaded, SoftwareOnlyPayload
from pact.common.contracts.configuration import read_flight_settings
from pact.common.settings_file import CardPurpose, make_card
from pact.ground.checkout import Checkout
from pact.ground.evidence import JUDGES, TESTS, Level, is_signed, parts_digest, read_result
from pact.ground.evidence import PARTS as PARTS_FILE

ROOT = Path(__file__).parents[3]
CARD = make_card(
    (ROOT / "config/books/flight_settings.json").read_bytes(),
    read_flight_settings,
    CardPurpose.TEST,
)
HEAD = "import pytest\npytestmark = pytest.mark.hardware\n"
PARTS = {
    "good": ("def test_good(payload, card): assert payload.loaded() and card", True),
    "bad": ("def test_bad(): assert False", False),
    "skipped": ("def test_skipped(): pytest.skip()", False),
    "untidy": (
        "@pytest.fixture\ndef f():\n    yield\n    assert False\ndef test_untidy(f): pass",
        False,
    ),
    "often": (
        "@pytest.mark.parametrize('n', [0, 1])\ndef test_often(n): assert n",
        False,
    ),
}


def write(folder: Path, text: str) -> None:
    """Save tests in a file with a new name, because Python remembers a module by its name."""
    (folder / f"test_{uuid.uuid4().hex}.py").write_text(text, encoding="utf-8")


def judge(folder: Path, *parts: str) -> dict[str, bool]:
    write(folder, "\n".join([HEAD, *(PARTS[part][0] for part in parts)]))
    found = run_tests(SoftwareOnlyPayload(), CARD, folder, folder / "report.xml")
    return {name.rpartition("test_")[2]: passed for name, passed in found.items()}


@settings(deadline=None, max_examples=15)
@given(parts=st.sets(st.sampled_from(sorted(PARTS)), min_size=1))
def test_only_a_test_that_ran_to_its_end_has_passed(parts: set[str]) -> None:
    with tempfile.TemporaryDirectory() as place:
        assert judge(Path(place), *parts) == {part: PARTS[part][1] for part in parts}
        assert "<testsuite" in (Path(place) / "report.xml").read_text(encoding="utf-8")


def test_a_test_that_never_ran_has_not_passed(tmp_path: Path) -> None:
    stop = "(request):\n    request.session.shouldfail = 'stop'\n    assert False\n"
    write(tmp_path, f"{HEAD}def test_a{stop}def test_b{stop}")
    found = run_tests(SoftwareOnlyPayload(), CARD, tmp_path, tmp_path / "report.xml")
    assert list(found.values()) == [False, False]


def test_nothing_outside_the_folder_changes_a_test(tmp_path: Path) -> None:
    inside = tmp_path / "in"
    inside.mkdir()
    fixture = "import pytest\n@pytest.fixture\ndef other(): return 1\n"
    (tmp_path / "conftest.py").write_text(fixture, encoding="utf-8")
    write(inside, f"{HEAD}def test_a(other): pass")
    found = run_tests(SoftwareOnlyPayload(), CARD, inside, tmp_path / "report.xml")
    assert list(found.values()) == [False]


def test_a_run_that_was_stopped_shows_nothing(tmp_path: Path) -> None:
    write(tmp_path, f"{HEAD}def test_a(): pytest.exit('stop')")
    with pytest.raises(ValueError, match="could not run: INTERRUPTED"):
        run_tests(SoftwareOnlyPayload(), CARD, tmp_path, tmp_path / "report.xml")


def test_tests_that_cannot_be_found_or_read_are_an_error(tmp_path: Path) -> None:
    for text in ("", "def test_a(): pass", "import nothing_like_this"):
        folder = tmp_path / str(len(text))
        folder.mkdir()
        write(folder, text)
        with pytest.raises(ValueError, match="the hardware tests could not run"):
            run_tests(SoftwareOnlyPayload(), CARD, folder, folder / "report.xml")


@pytest.fixture
def bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Give the command a key, a card and this repository, as if everything were committed."""
    key = str(tmp_path / "key")
    subprocess.check_call(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", key])
    (tmp_path / "card.json").write_bytes(CARD)
    paths = [*(ROOT / "packages").rglob("*.*"), *(ROOT / TESTS).glob("*.py"), ROOT / "uv.lock"]
    files = {
        path.relative_to(ROOT).as_posix(): path.read_bytes()
        for path in paths
        if path.is_file() and "__pycache__" not in path.parts
    }
    checkout = Checkout(commit="1" * 40, files=files)
    monkeypatch.setattr(bench_run, "read_checkout", Mock(return_value=checkout))
    monkeypatch.setattr(bench_run, "FOLDER", tmp_path / "results")
    monkeypatch.chdir(ROOT)
    command = ["pact-bench", str(tmp_path / "card.json"), "--key", key]
    monkeypatch.setattr(sys, "argv", command)
    return tmp_path


def test_a_card_that_passes_gets_a_signed_result(
    bench: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    bench_run.main()
    path = Path(capfd.readouterr().out.splitlines()[-1].removeprefix("signed at the level SIL: "))
    result = read_result(path.read_bytes())
    signers = b"pact-bench " + (bench / "key.pub").read_bytes()
    signature = path.with_name(f"{path.name}.sig").read_bytes()
    assert is_signed(path.read_bytes(), signature, signers)
    assert result.card == hashlib.sha256(CARD).hexdigest()
    assert result.commit == "1" * 40
    assert result.model == result.calibration == result.parts == ""
    assert result.report == hashlib.sha256(path.with_suffix(".xml").read_bytes()).hexdigest()
    assert len(result.tests) >= 2
    assert all(result.tests.values())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert path.name == f"{result.card[:8]}-{digest[:8]}.json"


def test_a_failed_test_is_kept_but_not_signed(bench: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench_run, "run_tests", failing)
    with pytest.raises(SystemExit, match=r"nothing is signed, because these failed: b$"):
        bench_run.main()
    names = sorted(path.suffix for path in (bench / "results").iterdir())
    assert names == [".json", ".xml"]


def failing(_payload: object, _card: bytes, _folder: Path, report: Path) -> dict[str, bool]:
    report.touch()
    return {"a": True, "b": False}


@pytest.mark.parametrize(
    ("name", "answer", "said"),
    [
        ("software", "0" * 64, "the payload has other software than this checkout"),
        ("loaded", Loaded(card="0" * 64, model="", calibration=""), "no longer has the card"),
    ],
)
def test_the_payload_has_to_be_what_the_result_says(
    bench: Path, monkeypatch: pytest.MonkeyPatch, name: str, answer: object, said: str
) -> None:
    monkeypatch.setattr(SoftwareOnlyPayload, name, Mock(return_value=answer))
    monkeypatch.setattr(bench_run, "run_tests", failing)
    with pytest.raises(SystemExit, match=said):
        bench_run.main()
    assert list(bench.rglob("*.sig")) == []


@pytest.mark.parametrize(
    ("record", "said"),
    [
        (None, "is missing or cannot be read"),
        ('[stage]\nmodel = "A"\nin_tests = ["hil"]\n', "or revision of these first: stage$"),
    ],
)
def test_real_parts_are_identified_before_a_long_run(
    bench: Path, monkeypatch: pytest.MonkeyPatch, record: str | None, said: str
) -> None:
    files = bench_run.read_checkout(bench).files
    if record is not None:
        files[PARTS_FILE] = record.encode()
    monkeypatch.setattr(SoftwareOnlyPayload, "level", Level.HIL)
    monkeypatch.setattr(bench_run, "run_tests", Mock(side_effect=AssertionError))
    with pytest.raises(SystemExit, match=said):
        bench_run.main()


def test_the_result_names_the_real_parts(bench: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    files = bench_run.read_checkout(bench).files
    files[PARTS_FILE] = b'[stage]\nserial = "7"\nin_tests = ["hil"]\n'
    monkeypatch.setattr(SoftwareOnlyPayload, "level", Level.HIL)
    bench_run.main()
    (path,) = (bench / "results").glob("*.json")
    assert read_result(path.read_bytes()).parts == parts_digest({"stage": {"serial": "7"}})


def test_the_command_explains_itself(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["other", "--help"])
    with pytest.raises(SystemExit):
        bench_run.main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "usage: pact-bench [-h] --key KEY card"
    assert "Test a card on the bench." in lines
    assert "  card        the settings card" in lines
    assert "  --key KEY   the private key that signs" in lines


def test_a_missing_card_or_key_is_explained(bench: Path) -> None:
    (bench / "key").unlink()
    with pytest.raises(SystemExit, match=r"^no signed result: .*ssh-keygen"):
        bench_run.main()
    (bench / "card.json").unlink()
    with pytest.raises(SystemExit, match=r"^no signed result: .*card\.json"):
        bench_run.main()


@pytest.mark.parametrize("name", ["bench_run", "payloads"])
def test_all_ground_software_that_helps_to_judge_is_in_the_digest(name: str) -> None:
    source = ROOT / f"packages/bench/src/pact/bench/{name}.py"
    nodes = ast.walk(ast.parse(source.read_text(encoding="utf-8")))
    used = {node.module or "" for node in nodes if isinstance(node, ast.ImportFrom)}
    paths = {
        f"packages/ground/src/{module.replace('.', '/')}.py"
        for module in used
        if module.startswith("pact.ground")
    }
    assert paths
    assert paths <= set(JUDGES)
