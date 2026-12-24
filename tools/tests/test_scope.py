"""A change must lead to every module it can affect directly, and to their tests."""

import json
from pathlib import Path

import pytest

from codecheck import scope

FILES = {
    "packages/one/src/pact/one/__init__.py": "from pact.one.base import f\n",
    "packages/one/src/pact/one/base.py": "def f() -> None: ...\n",
    "packages/one/src/pact/one/middle.py": "from pact.one import f\n",
    "packages/one/src/pact/one/top.py": "import pact.one.middle\n",
    "packages/one/src/pact/one/alone.py": "import json\n",
    "packages/one/tests/test_base.py": "from pact.one import f\n",
    "packages/one/tests/test_top.py": "from pact.one import top\n",
    "packages/one/tests/test_alone.py": "from pact.one.alone import json\n",
    "packages/two/src/pact/two/other.py": "from pact.one.top import pact\n",
    "tests/test_whole.py": "from pact.two import other\n",
}
ONE = "packages/one/src/pact/one/"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    for path, content in FILES.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(content, encoding="utf-8")
    return tmp_path


def names(paths: list[str]) -> set[str]:
    return {Path(path).stem for path in paths}


@pytest.mark.parametrize(
    ("changed", "sources", "tests"),
    [
        (f"{ONE}base.py", {"base", "__init__", "middle"}, {"test_base", "test_top"}),
        (f"{ONE}top.py", {"top", "other"}, {"test_top", "test_whole"}),
        (f"{ONE}alone.py", {"alone"}, {"test_alone"}),
        ("packages/one/tests/test_alone.py", {"alone"}, {"test_alone"}),
        ("docs/notes.md", set[str](), set[str]()),
    ],
)
def test_a_change_leads_to_its_importers(
    root: Path, changed: str, sources: set[str], tests: set[str]
) -> None:
    chosen = scope.scope(root, {changed})
    assert (names(chosen.sources), names(chosen.tests)) == (sources, tests)


def test_a_deleted_test_leads_to_its_whole_package(root: Path) -> None:
    chosen = scope.scope(root, {"packages/two/tests/test_gone.py"})
    assert names(chosen.sources) == {"other"}
    assert names(scope.scope(root, {"packages/one/tests/test_gone.py"}).sources) >= {"alone", "top"}


@pytest.mark.parametrize("changed", [None, {"pyproject.toml"}, {"tools/codecheck/faults.py"}])
def test_everything_is_checked_when_anything_can_be_affected(
    root: Path, changed: set[str] | None
) -> None:
    chosen = scope.scope(root, changed)
    assert len(chosen.sources) + len(chosen.tests) == len(FILES)


def test_the_factory_can_say_what_changed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    listed = tmp_path / "changed.json"
    listed.write_text(json.dumps(["a.py"]), encoding="utf-8")
    monkeypatch.setenv(scope.CHANGED, str(listed))
    assert scope.changed_paths(tmp_path, "") == {"a.py"}
    monkeypatch.delenv(scope.CHANGED)
    assert scope.changed_paths(tmp_path, "") is None
