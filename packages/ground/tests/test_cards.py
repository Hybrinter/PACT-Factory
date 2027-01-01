"""Unit tests for pact.ground.cards."""

import hashlib
import json
import tempfile
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.common.contracts.configuration import read_flight_settings
from pact.common.settings_file import CardPurpose, read_card
from pact.ground import cards

ROOT = Path(__file__).parents[3]
BOOK = ROOT / cards.BOOK


@given(gain=st.floats(0.1, 100))
def test_a_card_is_named_by_its_purpose_and_digest(gain: float) -> None:
    content = json.loads(BOOK.read_bytes())
    content["imaging"]["visible"]["gain_factor"]["value"] = gain
    with tempfile.TemporaryDirectory() as place:
        book = Path(place) / "flight_settings.json"
        book.write_text(json.dumps(content), encoding="utf-8")
        path = cards.save_card(book, Path(place) / "new/build", CardPurpose.TEST)
        card = path.read_bytes()
        assert cards.save_card(book, path.parent, CardPurpose.TEST) == path
    assert path.parent == Path(place) / "new/build"
    assert path.name == f"test-{hashlib.sha256(card).hexdigest()[:8]}.json"
    assert (
        read_card(card, read_flight_settings, allow_test=True).imaging.visible.gain_factor == gain
    )


def test_the_command_makes_a_test_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(cards, "BOOK", BOOK)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["pact-card"])
    cards.main()
    digest, name = capsys.readouterr().out.split("  ")
    assert name.endswith(".json\n")
    name = name.strip()
    assert name == f"build/test-{digest[:8]}.json"
    assert hashlib.sha256((tmp_path / name).read_bytes()).hexdigest() == digest


def test_the_command_says_why_there_is_no_flight_card(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = json.loads(BOOK.read_bytes())
    content["imaging"]["max_camera_duty_share"]["status"] = "provisional"
    book = tmp_path / "flight_settings.json"
    book.write_text(json.dumps(content), encoding="utf-8")
    monkeypatch.setattr(cards, "BOOK", book)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["pact-card", "--flight"])
    with pytest.raises(
        SystemExit, match=r"^no card: not settled: .*imaging\.max_camera_duty_share"
    ):
        cards.main()
    assert list(tmp_path.iterdir()) == [book]


def test_a_missing_book_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(OSError, match=r"no\.json"):
        cards.save_card(tmp_path / "no.json", tmp_path, CardPurpose.TEST)


def test_the_command_explains_itself(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("sys.argv", ["other", "--help"])
    with pytest.raises(SystemExit):
        cards.main()
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "usage: pact-card [-h] [--flight]"
    assert "Make a settings card." in lines
    assert lines[-1].endswith("  refuse values that are not settled")
