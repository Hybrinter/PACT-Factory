"""Marked documents must be refused, and talk about the rule must not."""

from pathlib import Path

import pytest

from codecheck import cui

# Every marking is put together here, so that this file does not carry one.
MARK = "C" + "UI"
MARKED = [
    f"{MARK}//SP-EXPT\n",
    f"Title\n\n  {MARK}  \n",
    f"({MARK}) The orbit is as follows.\n",
    f"{MARK} Category: export\n",
    "CONTROLLED UNCLASSIFIED" + " INFORMATION\n",
    "Limited Dissemination" + " Control: NOFORN\n",
    "Distribution Statement" + " D. Department of Defense only.\n",
    "This drawing is export-" + "controlled.\n",
    "WARNING - This document" + " contains technical data whose export is restricted\n",
]
FINE = [
    "Never commit CUI documents, or details taken from them.\n",
    "Controlled unclassified information (CUI) stays out of this repository.\n",
    "Distribution Statement A. Approved for public release.\n",
    "The gimbal is controlled by the motion process.\n",
]


def rules(root: Path) -> set[str]:
    return {finding.rule for finding in cui.check(root)[0]}


@pytest.mark.parametrize("text", MARKED)
def test_a_marking_is_found(tmp_path: Path, text: str) -> None:
    (tmp_path / "notes.md").write_text(text, encoding="utf-8")
    assert rules(tmp_path) == {"MARK"}


@pytest.mark.parametrize("text", FINE)
def test_talking_about_the_rule_is_fine(tmp_path: Path, text: str) -> None:
    (tmp_path / "notes.md").write_text(text, encoding="utf-8")
    assert rules(tmp_path) == set()


def test_a_marked_name_is_found(tmp_path: Path) -> None:
    (tmp_path / f"{MARK}_interface.txt").write_text("text", encoding="utf-8")
    assert rules(tmp_path) == {"MARK"}


def test_a_document_that_cannot_be_read_is_refused(tmp_path: Path) -> None:
    (tmp_path / "interface.pdf").write_bytes(b"%PDF-1.7\n\xe2\xe3\xcf\xd3\0")
    assert rules(tmp_path) == {"KIND"}


def test_the_line_of_a_marking_is_given(tmp_path: Path) -> None:
    (tmp_path / "notes.md").write_text(f"one\ntwo\n{MARK}//BASIC\n", encoding="utf-8")
    assert [finding.line for finding in cui.check(tmp_path)[0]] == [3]


def test_the_exit_code_says_what_was_found(tmp_path: Path) -> None:
    assert cui.main([str(tmp_path)]) == 2
    (tmp_path / "notes.md").write_text(FINE[0], encoding="utf-8")
    assert cui.main([str(tmp_path)]) == 0
    (tmp_path / "notes.md").write_text(MARKED[0], encoding="utf-8")
    assert cui.main([str(tmp_path)]) == 1


def test_this_repository_passes() -> None:
    root = Path(__file__).resolve().parents[2]
    assert cui.main([str(root)]) == 0
