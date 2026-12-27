"""Unit tests for pact.ground.checkout."""

import subprocess
import tempfile
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pact.ground.checkout import read_checkout


def git(root: Path, *arguments: str) -> str:
    settings = ("user.name=x", "user.email=x@example.org", "core.autocrlf=false")
    options = [part for setting in settings for part in ("-c", setting)]
    return subprocess.check_output(["git", "-C", str(root), *options, *arguments], text=True)


@settings(deadline=None, max_examples=15)
@given(content=st.binary(), name=st.sampled_from(["a.txt", "ä b.txt"]))
def test_every_committed_file_is_read(content: bytes, name: str) -> None:
    with tempfile.TemporaryDirectory() as place:
        root = Path(place)
        (root / "in").mkdir()
        (root / "in" / name).write_bytes(content)
        git(root, "init", "--quiet")
        with pytest.raises(ValueError, match="no repository with a commit"):
            read_checkout(root)
        git(root, "add", "-A")
        git(root, "commit", "--quiet", "--message", "x")
        found = read_checkout(root)
        assert found.files == {f"in/{name}": content}
        assert found.commit == git(root, "rev-parse", "HEAD").strip()
        (root / "new.txt").touch()
        with pytest.raises(ValueError, match=r"^commit or remove these first:\n\?\? new\.txt$"):
            read_checkout(root)
