"""A retired name must be found wherever it hides, and ordinary words must be left alone."""

from pathlib import Path

import pytest

from codecheck import vocabulary

ENTRIES = """\
[delivery_run]
means = "One round of the postman."
retired = ["dispatch"]

[stamp_area]
means = "Where the stamp goes."
retired = ["seal_shape"]
"""


def fill(root: Path, entries: str = ENTRIES, **texts: str) -> None:
    for name, text in {
        vocabulary.VOCABULARY: entries,
        vocabulary.UNITS: "class Radians(_Quantity):\n",
        **{name.replace("__", "."): text for name, text in texts.items()},
    }.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")


def found(root: Path) -> list[tuple[str, int, str]]:
    return [(f.path, f.line, f.rule) for f in vocabulary.check(root)]


@pytest.mark.parametrize(
    "text",
    [
        "seal_shape",
        "seal_shapes",
        "last_seal_shape_area",
        "SEAL_SHAPE",
        "SealShape",
        "BestSealShapeSoFar",
        "seal-shape",
        "Seal shape",
        "the seal\nshape",
    ],
)
def test_every_spelling_of_a_retired_name_is_found(tmp_path: Path, text: str) -> None:
    fill(tmp_path, a__md=text)
    assert [(path, rule) for path, _, rule in found(tmp_path)] == [("a.md", "RETIRED")]


def test_other_words_are_left_alone(tmp_path: Path) -> None:
    fill(tmp_path, a__md="seal. Shapes of seal; seal_shaped stamps; a dispatch.")
    assert found(tmp_path) == []


def test_a_retired_word_counts_in_python_names_only(tmp_path: Path) -> None:
    fill(tmp_path, a__py='text = "a dispatch"\nlast_dispatch = 1\n')
    assert found(tmp_path) == [("a.py", 2, "RETIRED")]


def test_a_file_name_counts(tmp_path: Path) -> None:
    fill(tmp_path, seal_shape__py="")
    assert found(tmp_path) == [("seal_shape.py", 1, "RETIRED")]


def test_old_briefs_keep_their_names(tmp_path: Path) -> None:
    fill(tmp_path)
    (tmp_path / "specs").mkdir()
    (tmp_path / "specs/brief.md").write_text("seal_shape", encoding="utf-8")
    assert found(tmp_path) == []


@pytest.mark.parametrize(
    ("entries", "problem"),
    [
        ("[plume]\n", "`means`"),
        ("[plume]\nmeans = 'x'\nwhy = 'y'\n", "`why` is not a field"),
        (f"[plume]\nmeans = '{'x' * 161}'\n", "161 characters"),
        ("[plume]\nmeans = '''x\ny'''\n", "one line"),
        ("[plume]\nmeans = ''\n", "`means`"),
        ("[plume]\nmeans = 'x'\nretired = 'smoke_cloud'\n", "list of names"),
        ("[plume]\nmeans = 'x'\nunit = 'Miles'\n", "`Miles` is not a unit"),
        ("[Plume]\nmeans = 'x'\n", "lower case"),
        ("[pass]\nmeans = 'x'\n", "Python itself"),
        ("[b]\nmeans = 'x'\n[a]\nmeans = 'y'\n", "alphabetical"),
        ("[a]\nmeans = 'x'\nretired = ['b']\n[b]\nmeans = 'y'\n", "an entry of its own"),
        (
            "[a]\nmeans = 'x'\nretired = ['c']\n[b]\nmeans = 'y'\nretired = ['c']\n",
            "already retired under [a]",
        ),
    ],
)
def test_a_bad_entry_is_explained(tmp_path: Path, entries: str, problem: str) -> None:
    fill(tmp_path, entries)
    messages = [finding.message for finding in vocabulary.check(tmp_path)]
    assert len(messages) == 1
    assert problem in messages[0]


def test_the_exit_code_says_what_was_found(tmp_path: Path) -> None:
    assert vocabulary.main([str(tmp_path)]) == 2
    fill(tmp_path, "# Only a comment.\n")
    assert vocabulary.main([str(tmp_path)]) == 2
    fill(tmp_path)
    assert vocabulary.main([str(tmp_path)]) == 0
    fill(tmp_path, a__md="seal_shape")
    assert vocabulary.main([str(tmp_path)]) == 1
