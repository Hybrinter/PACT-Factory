"""Create an empty package and register it wherever the checks look for packages.

uv run tools/new_package.py NAME
"""

import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = "flight"
# What each list in the root pyproject.toml starts with, and the entry a package needs there.
# The first layer is the highest, so nothing may import a new package until the owner moves it.
PLACES = (
    ("workspace = [", '"pact-{name}", '),
    ("[tool.uv.sources]\n", "pact-{name} = {{ workspace = true }}\n"),
    ("root_packages = [", '"pact.{name}", '),
    ('below them"\ntype = "layers"\nlayers = [\n', '    "pact.{name}",\n'),
)


def register(settings: str, name: str) -> str:
    """Add a package to every list of packages in the root settings."""
    for start, entry in PLACES:
        if settings.count(start) != 1:
            raise ValueError(f"pyproject.toml must contain {start!r} exactly once")
        settings = settings.replace(start, start + entry.format(name=name))
    return settings


def package_settings(template: str, name: str) -> str:
    """Write a package's settings from those of another, with `common` as its one dependency."""
    settings = template.replace(f"pact-{TEMPLATE}", f"pact-{name}")
    settings = settings.replace(f"pact.{TEMPLATE}", f"pact.{name}")
    settings = re.sub(r"(?m)^description = .*$", f'description = "PACT {name} software"', settings)
    settings = re.sub(r"(?m)^# Everything listed here is installed .*\n", "", settings)
    return re.sub(r"(?ms)^dependencies = \[.*?\]$", 'dependencies = ["pact-common"]', settings)


def create(root: Path, name: str) -> None:
    """Create the package's files, then register it."""
    package, template = root / "packages" / name, root / "packages" / TEMPLATE
    settings = root / "pyproject.toml"
    registered = register(settings.read_text(encoding="utf-8"), name)
    code = package / "src" / "pact" / name
    code.mkdir(parents=True)
    (package / "tests").mkdir()
    (code / "__init__.py").write_text(
        f'"""PACT {name} software."""\n', encoding="utf-8", newline="\n"
    )
    (code / "py.typed").touch()
    shutil.copyfile(template / "LICENSE", package / "LICENSE")
    own = package_settings((template / "pyproject.toml").read_text(encoding="utf-8"), name)
    (package / "pyproject.toml").write_text(own, encoding="utf-8", newline="\n")
    settings.write_text(registered, encoding="utf-8", newline="\n")


def main(arguments: list[str]) -> int:
    """Check the name, create the package and say what is left to do."""
    if len(arguments) != 1 or not re.fullmatch(r"[a-z][a-z0-9]*", arguments[0]):
        print("usage: uv run tools/new_package.py NAME (lower-case letters and digits)")
        return 2
    name = arguments[0]
    if (ROOT / "packages" / name).exists():
        print(f"packages/{name} already exists")
        return 2
    create(ROOT, name)
    print(f"created packages/{name}. Choose its place under `layers` in pyproject.toml,")
    print("then run `uv sync`")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
