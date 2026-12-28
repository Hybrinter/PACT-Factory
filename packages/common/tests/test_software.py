"""Unit tests for pact.common.software."""

import re
from importlib import metadata

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.common.software import LIBRARIES, installed_software, software_digest

VERSIONS = dict.fromkeys(LIBRARIES, "1.0")
FILES = st.dictionaries(st.text(min_size=1), st.binary(), min_size=1)


@given(files=FILES, more=st.binary(min_size=1), library=st.sampled_from(LIBRARIES))
def test_every_difference_changes_the_digest(
    files: dict[str, bytes], more: bytes, library: str
) -> None:
    digest = software_digest(files, VERSIONS)
    assert re.fullmatch("[0-9a-f]{64}", digest)
    assert software_digest(dict(reversed(files.items())), VERSIONS) == digest
    path = next(iter(files))
    others = [
        software_digest(files | {path: files[path] + b"x" + more}, VERSIONS),
        software_digest({**files, path + "x" * 99: more}, VERSIONS),
        software_digest(files, VERSIONS | {library: "1.0.1"}),
    ]
    assert len({digest, *others}) == 4


def test_line_endings_do_not_count() -> None:
    unix, windows = {"a.py": b"a\nb\n"}, {"a.py": b"a\r\nb\r\n"}
    assert software_digest(unix, VERSIONS) == software_digest(windows, VERSIONS)
    assert software_digest(unix, VERSIONS) != software_digest({"a.py": b"ab"}, VERSIONS)


def test_nothing_may_be_left_out() -> None:
    with pytest.raises(ValueError, match=r"^there is no software$"):
        software_digest({}, VERSIONS)
    for libraries in (
        {**VERSIONS, "torch": "2"},
        {n: v for n, v in VERSIONS.items() if n != "numpy"},
    ):
        with pytest.raises(ValueError, match=r"do not fly: (torch|numpy)$"):
            software_digest({"a.py": b""}, libraries)


def test_a_missing_library_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    def version(name: str) -> str:
        if name == "scipy":
            raise metadata.PackageNotFoundError(name)
        return "1.0"

    monkeypatch.setattr(metadata, "version", version)
    with pytest.raises(ValueError, match=r"^a library is not installed: scipy$"):
        installed_software()
