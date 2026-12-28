"""Unit tests for pact.ground.software, with this repository."""

import tomllib
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.common.software import LIBRARIES, installed_software, software_digest
from pact.ground.software import LOCK, expected_software

ROOT = Path(__file__).parents[3]
OWN = "packages/flight/src/pact/flight/a.py"
VERSIONS = dict.fromkeys(LIBRARIES, "1.0")


def lock(*names: str) -> bytes:
    return "".join(f'[[package]]\nname = "{n}"\nversion = "1.0"\n' for n in names).encode()


def repository() -> dict[str, bytes]:
    paths = [path for path in (ROOT / "packages").rglob("*") if path.is_file()]
    return {
        path.relative_to(ROOT).as_posix(): path.read_bytes()
        for path in [*paths, ROOT / LOCK]
        if "__pycache__" not in path.parts
    }


def test_a_checkout_and_its_installation_have_the_same_digest() -> None:
    files = repository()
    assert expected_software(files) == installed_software()
    assert expected_software(files | {OWN: b"new"}) != installed_software()


def test_the_list_of_libraries_is_what_uv_installs_for_flight() -> None:
    packages: dict[str, Any] = {
        package["name"]: package
        for package in tomllib.loads((ROOT / LOCK).read_text(encoding="utf-8"))["package"]
    }
    flight = packages["pact-flight"]
    needed = {need["name"] for need in flight["optional-dependencies"]["gimbal"]} | {"pact-flight"}
    for _ in packages:
        needed |= {n["name"] for name in needed for n in packages[name].get("dependencies", [])}
    assert {name for name in needed if not name.startswith("pact-")} == set(LIBRARIES)


@given(
    path=st.sampled_from(
        ["packages/flight/tests/test_a.py", "packages/ground/src/pact/ground/a.py", "README.md"]
    ),
    content=st.binary(),
)
def test_only_what_flies_counts(path: str, content: bytes) -> None:
    files = {OWN: b"a", LOCK: lock(*LIBRARIES, "ruff")}
    digest = software_digest({"pact/flight/a.py": b"a"}, VERSIONS)
    assert expected_software(files) == expected_software(files | {path: content}) == digest


def test_a_damaged_lock_file_is_refused() -> None:
    with pytest.raises(ValueError, match=r"^there is no uv\.lock$"):
        expected_software({OWN: b"a"})
    with pytest.raises(ValueError, match="do not fly"):
        expected_software({OWN: b"a", LOCK: lock("numpy")})
    with pytest.raises(ValueError, match="lists no packages"):
        expected_software({OWN: b"a", LOCK: b""})
    with pytest.raises(ValueError, match="several versions"):
        expected_software({OWN: b"a", LOCK: lock(*LIBRARIES, "numpy")})
    with pytest.raises(ValueError, match="no software"):
        expected_software({LOCK: lock(*LIBRARIES)})
