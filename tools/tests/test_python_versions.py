"""Everything runs on the Python version of the payload."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_one_python_version_is_used_everywhere() -> None:
    version = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    major, minor = map(int, version.split("."))
    settings = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert settings["tool"]["ruff"]["target-version"] == f"py{major}{minor}"
    assert settings["tool"]["pyrefly"]["python-version"] == version
    for path in [ROOT / "pyproject.toml", *ROOT.glob("packages/*/pyproject.toml")]:
        project = tomllib.loads(path.read_text(encoding="utf-8"))["project"]
        assert project["requires-python"] == f">={version},<{major}.{minor + 1}", path
    container = (ROOT / ".factory/Containerfile").read_text(encoding="utf-8")
    assert set(re.findall(r"python[:]?(\d+\.\d+)", container)) == {version}
