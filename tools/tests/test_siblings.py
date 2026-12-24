"""Every package declares the sibling packages that it imports."""

import ast
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def undeclared(package: Path) -> set[str]:
    """List the sibling packages that a package imports but does not declare."""
    settings = tomllib.loads((package / "pyproject.toml").read_text(encoding="utf-8"))
    names: set[str] = set()
    for path in package.glob("src/**/*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names |= {alias.name for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                names |= {f"{node.module}.{alias.name}" for alias in node.names}
    siblings = {f"pact-{name.split('.')[1]}" for name in names if name.startswith("pact.")}
    return siblings - {f"pact-{package.name}", *settings["project"]["dependencies"]}


def test_every_package_declares_the_siblings_it_imports() -> None:
    assert {p.name: undeclared(p) for p in ROOT.glob("packages/*") if undeclared(p)} == {}


def test_an_undeclared_sibling_is_noticed(tmp_path: Path) -> None:
    package = tmp_path / "imaging"
    code = package / "src/pact/imaging"
    code.mkdir(parents=True)
    (package / "pyproject.toml").write_text("[project]\ndependencies = []\n", encoding="utf-8")
    (code / "__init__.py").write_text(
        "from pact.contracts import units\nfrom pact.imaging import other\n", encoding="utf-8"
    )
    assert undeclared(package) == {"pact-contracts"}
