"""Flight code and its tests are formatted and linted for an older Python than the tools."""

from pathlib import Path

import pytest

import fix

ROOT = Path(__file__).resolve().parents[2]
OLD = "(ValueError, TypeError)"
NEW = "ValueError, TypeError"  # valid from Python 3.14 on


@pytest.mark.parametrize(
    ("folder", "fixed", "findings"), [("packages", OLD, 1), ("tests", OLD, 1), ("tools", NEW, 0)]
)
def test_only_the_tools_may_use_syntax_newer_than_flight_code(
    folder: str, fixed: str, findings: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(settings, encoding="utf-8")
    monkeypatch.setattr(fix, "ROOT", tmp_path)
    path = tmp_path / folder / "example.py"
    path.parent.mkdir()
    source = "try:\n    print()\nexcept {}:\n    print()\n"
    path.write_text(source.format(OLD), encoding="utf-8")
    assert fix.main([]) == 0
    assert path.read_text(encoding="utf-8") == source.format(fixed)
    path.write_text(source.format(NEW), encoding="utf-8")
    assert fix.ruff("check", "--select", "E9", str(path)) == findings
