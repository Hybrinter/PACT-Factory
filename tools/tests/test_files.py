"""Checks that read every file must see the same files with and without git."""

import subprocess
from pathlib import Path

from codecheck import files


def fill(root: Path) -> None:
    for name in (".github/a.yml", "docs/b.md", "build/c.txt", ".cache/d", "x/__pycache__/e.pyc"):
        path = root / name
        path.parent.mkdir(parents=True)
        path.write_text("text", encoding="utf-8")
    (root / ".gitignore").write_text("build/\n.cache/\n__pycache__/\n", encoding="utf-8")


def test_the_same_files_are_found_with_and_without_git(tmp_path: Path) -> None:
    fill(tmp_path)
    expected = [".github/a.yml", ".gitignore", "docs/b.md"]
    assert files.tracked(tmp_path) == expected
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    assert files.tracked(tmp_path) == expected


def test_only_plain_text_is_read(tmp_path: Path) -> None:
    path = tmp_path / "file"
    path.write_text("café", encoding="utf-8")
    assert files.read(path) == "café"
    path.write_bytes(b"a\0b")
    assert files.read(path) is None
    path.write_bytes(b"\xff\xfe")
    assert files.read(path) is None
