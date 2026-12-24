"""Every package must be registered, or the import rules silently leave it out."""

import shutil
import tomllib
from pathlib import Path
from typing import Any

import pytest

import new_package

ROOT = Path(__file__).resolve().parents[2]


def unregistered(root: Path) -> dict[str, set[str]]:
    """List, for each place that must name every package, the names missing or unknown there."""
    settings: dict[str, Any] = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    names = {path.parent.name for path in root.glob("packages/*/pyproject.toml")}
    projects, modules = {f"pact-{name}" for name in names}, {f"pact.{name}" for name in names}
    linter = settings["tool"]["importlinter"]
    layers = next(c["layers"] for c in linter["contracts"] if c["id"] == "package-layers")
    layered = {module.strip() for layer in layers for module in layer.split("|")}
    differences = {
        "dependency-groups.workspace": set(settings["dependency-groups"]["workspace"]) ^ projects,
        "tool.uv.sources": set(settings["tool"]["uv"]["sources"]) ^ projects,
        "tool.importlinter.root_packages": set(linter["root_packages"]) ^ modules,
        "layers of package-layers": layered ^ modules,
    }
    return {place: wrong for place, wrong in differences.items() if wrong}


@pytest.fixture
def copy(tmp_path: Path) -> Path:
    shutil.copyfile(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    for path in ROOT.glob("packages/*/pyproject.toml"):
        package = tmp_path / path.parent.relative_to(ROOT)
        package.mkdir(parents=True)
        shutil.copyfile(path, package / "pyproject.toml")
        shutil.copyfile(path.parent / "LICENSE", package / "LICENSE")
    return tmp_path


def test_every_package_is_registered() -> None:
    assert unregistered(ROOT) == {}


def test_an_unregistered_package_is_noticed_everywhere(copy: Path) -> None:
    package = copy / "packages/example"
    package.mkdir()
    (package / "pyproject.toml").touch()
    assert set(map(frozenset, unregistered(copy).values())) == {
        frozenset({"pact-example"}),
        frozenset({"pact.example"}),
    }
    assert len(unregistered(copy)) == len(new_package.PLACES)


def test_a_new_package_is_complete_and_registered(copy: Path) -> None:
    new_package.create(copy, "example")
    assert unregistered(copy) == {}
    package = copy / "packages/example"
    settings = tomllib.loads((package / "pyproject.toml").read_text(encoding="utf-8"))
    assert settings["project"]["name"] == "pact-example"
    assert settings["project"]["dependencies"] == ["pact-contracts"]
    assert settings["tool"]["uv"]["build-backend"]["module-name"] == "pact.example"
    assert (package / "src/pact/example/py.typed").is_file()
    assert (package / "LICENSE").is_file()


@pytest.mark.parametrize("arguments", [[], ["Bad-Name"], ["../up"], ["flight"], ["a", "b"]])
def test_a_wrong_name_is_refused(arguments: list[str]) -> None:
    assert new_package.main(arguments) == 2
