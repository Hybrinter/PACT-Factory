"""A rename must reach every spelling in every file, and must never merge two ideas."""

import subprocess
from pathlib import Path

import pytest

import rename
from codecheck import vocabulary

ENTRIES = """\
# About this file.

[parcel]
means = "What someone sends."

[stamp_area]
means = "Where a stamp goes on a parcel."
retired = ["seal_shape"]
"""


@pytest.fixture
def root(tmp_path: Path) -> Path:
    for name, text in {
        vocabulary.VOCABULARY: ENTRIES,
        vocabulary.UNITS: "",
        "parcel.py": "import a\n",
        "specs/brief.md": "parcel\n",
        "tests/acceptance/test_a.py": "parcel = 1\n",
    }.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "-A")
    git(tmp_path, "-c", "user.name=a", "-c", "user.email=a", "-c", "core.hooksPath=", *COMMIT)
    return tmp_path


COMMIT = ("commit", "-q", "-m", "a")


def git(root: Path, *arguments: str) -> None:
    subprocess.run(["git", *arguments], cwd=root, check=True)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("last_stamp_area = StampArea()\n", "last_post_zone_map = PostZoneMap()\n"),
        ("STAMP_AREA = 1\n", "POST_ZONE_MAP = 1\n"),
        ('"""Stamp areas and a stamp area."""\n', '"""Post zone maps and a post zone map."""\n'),
        ('"""See `stamp_area`."""\n', '"""See `post_zone_map`."""\n'),
    ],
)
def test_every_spelling_is_kept(before: str, after: str) -> None:
    assert rename.replace("a.py", before, "stamp_area", "post_zone_map") == after


@pytest.mark.parametrize(
    ("path", "before", "after"),
    [
        (
            "a.py",
            "class Parcel:\n    parcels = 1\n",
            "class MailBag:\n    mail_bags = 1\n",
        ),
        ("a.py", '"""Parcel by parcel."""\n', '"""Mail bag by mail bag."""\n'),
        (
            "a.md",
            "`parcel` in flight.parcel.start\n",
            "`mail_bag` in flight.mail_bag.start\n",
        ),
        ("a.md", "After a parcel. Next\n", "After a mail bag. Next\n"),
    ],
)
def test_one_word_becomes_two(path: str, before: str, after: str) -> None:
    assert rename.replace(path, before, "parcel", "mail_bag") == after


def test_files_and_the_vocabulary_follow(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert rename.main(["parcel", "mail_bag"], root) == 0
    assert "tests/acceptance/test_a.py" in capsys.readouterr().out
    assert (root / "mail_bag.py").is_file()
    assert not (root / "parcel.py").exists()
    assert (root / "specs/brief.md").read_text(encoding="utf-8") == "parcel\n"
    assert vocabulary.check(root) == []
    assert (root / vocabulary.VOCABULARY).read_text(encoding="utf-8") == (
        "# About this file.\n\n"
        '[mail_bag]\nmeans = "What someone sends."\nretired = ["parcel"]\n\n'
        '[stamp_area]\nmeans = "Where a stamp goes on a mail bag."\n'
        'retired = ["seal_shape"]\n'
    )


def test_a_rename_can_be_taken_back(root: Path) -> None:
    before = (root / "tests/acceptance/test_a.py").read_text(encoding="utf-8")
    rename.rename(root, "parcel", "mail_bag")
    assert rename.refusal(root, "mail_bag", "parcel") is None
    rename.rename(root, "mail_bag", "parcel")
    assert (root / "tests/acceptance/test_a.py").read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    ("old", "new", "reason"),
    [
        ("nothing", "mail_bag", "no entry"),
        ("parcel", "MailBag", "lower case"),
        ("parcel", "stamp_area", "belongs to [stamp_area]"),
        ("parcel", "seal_shape", "belongs to [stamp_area]"),
        ("parcel", "quick_look", "already used"),
    ],
)
def test_a_rename_that_would_mix_ideas_is_refused(
    root: Path, old: str, new: str, reason: str
) -> None:
    (root / "a.md").write_text("A quick look at it.\n", encoding="utf-8")
    assert reason in (rename.refusal(root, old, new) or "")


def test_unfinished_work_is_not_mixed_in(root: Path) -> None:
    (root / "a.md").write_text("text", encoding="utf-8")
    assert rename.main(["parcel", "mail_bag"], root) == 1
    assert rename.main(["parcel"], root) == 2


def test_line_endings_stay_as_they_are(root: Path) -> None:
    (root / "a.py").write_bytes(b"parcel = 1\r\nother = 2\r\n")
    rename.rename(root, "parcel", "mail_bag")
    assert (root / "a.py").read_bytes() == b"mail_bag = 1\r\nother = 2\r\n"
