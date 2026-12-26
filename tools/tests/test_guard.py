"""The guard must report every change to the checks, and stay quiet about other changes.

The examples edit this repository's real settings, so they also show that its rules fit them.
"""

import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from codecheck import guard

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = "pyproject.toml"
CONTRACT = ".factory/repo.yaml"
CI = ".github/workflows/ci.yml"
RULES = "tools/codecheck/rules.py"
TESTS = "tools/tests/test_rules.py"
CODE = "packages/flight/src/pact/flight/hello.py"
PACKAGE = "packages/flight/pyproject.toml"
UNUSED = "DEP002" + (ROOT / PACKAGE).read_text(encoding="utf-8").partition("DEP002")[2]
APPROVED = "tests/acceptance/test_units_at_run_time.py"
LOCK = "uv.lock"
SIBLING = "pact-flight = { workspace = true }"
LOCKED = """
revision = 3

[options]
exclude-newer = "2026-12-18"
exclude-newer-span = "P7D"

[[package]]
name = "pact"
source = { virtual = "." }
dev-dependencies = { dev = [{ name = "pytest-timeout" }, { name = "ruff" }] }
[[package]]
name = "ruff"
version = "0.16"
source = { registry = "https://pypi.org/simple" }

[[package]]
name = "numpy"
version = "2.1"
source = { registry = "https://pypi.org/simple" }
wheels = [{ url = "https://files.pythonhosted.org/numpy.whl", hash = "x" }]

[[package]]
name = "torch"
version = "2.1"
source = { registry = "https://download.pytorch.org/whl" }
"""
READ = (SETTINGS, CONTRACT, CI, RULES, TESTS, CODE, PACKAGE, APPROVED, ".gitignore", "CODEOWNERS")
FILES = {path: (ROOT / path).read_text(encoding="utf-8") for path in READ} | {
    "tools/tests/examples/bad.txt": "while True: ...\n",
    LOCK: LOCKED,
}


def edit(path: str, old: str, new: str) -> list[str]:
    """Report what the guard says after one replacement in one file. LAST stands for its end."""
    before = FILES[path]
    after = before + new if old == "LAST" else before.replace(old, new, 1)
    assert after != before
    return guard.problems(FILES, FILES | {path: after})


@pytest.mark.parametrize(
    ("path", "old", "new", "said"),
    [
        (SETTINGS, 'select = ["ALL"]', 'select = ["E"]', "gained `E` and lost `ALL`"),
        (SETTINGS, '    "CPY",', '    "CPY",\n    "ANN",', "gained `ANN`"),
        (SETTINGS, '    "CPY",    # no copyright header has been chosen\n', "", "lost `CPY`"),
        (SETTINGS, "max-complexity = 15", "max-complexity = 40", "from `15` to `40`"),
        (SETTINGS, "max-complexity = 15", "max-complexity = 10", "from `15` to `10`"),
        (SETTINGS, "max-complexity = 15", "", "max-complexity` was removed"),
        (SETTINGS, "[tool.ruff.lint]", "[tool.ruff.lint]\npreview = false", "preview` was added"),
        (
            SETTINGS,
            "[tool.ruff.lint]",
            "[tool.ruff.lint.pylint]\nmax-args = 999\n[tool.ruff.lint]",
            "max-args` was added as `999`",
        ),
        (SETTINGS, "fail_under = 90", "fail_under = 95", "from `90` to `95`"),
        (SETTINGS, 'filterwarnings = ["error"]', "filterwarnings = []", "lost `error`"),
        (SETTINGS, "powerful = [", 'powerful = ["pact.flight.a.move", ', "gained `pact.flight"),
        (SETTINGS, "[tool.ruff]", "[tool.new]\nx = 1\n[tool.ruff]", "tool new x` was added"),
        (SETTINGS, "[tool.ruff]", "[tool.ruff", "cannot be read"),
        (SETTINGS, '"ruff>=0.16"', '"ruff>=0.17"', "gained `ruff>=0.17`"),
        (SETTINGS, "package = false", 'package = false\nindex-url = "x"', "index-url` was added"),
        (CONTRACT, "  - {id: rules,", "  - {id: other,", "`checks rules` was removed"),
        (CONTRACT, "checks:\n", 'checks:\n  - {id: new, run: "x"}\n', "`checks new` was added"),
        (CONTRACT, "timeout: 10m", "timeout: 20m", "from `10m` to `20m`"),
        (CONTRACT, "protected:\n", 'protected:\n  - "docs/**"\n', "gained `docs/**`"),
        (CONTRACT, "  - '#\\s*type:\\s*ignore'\n", "", "forbid_added` lost"),
        (CONTRACT, "approvers: [", "approvers: [someone, ", "`approvers` gained `someone`"),
        (CONTRACT, "# The factory runs", "# It runs", "repo.yaml: changed"),
        (
            CI,
            "      - name: Every static check\n",
            "      - name: Typing\n",
            "Every static check` was removed",
        ),
        (
            CI,
            "      - name: Every static check\n",
            "      - name: New\n        run: new\n      - name: Every static check\n",
            "New` was added",
        ),
        (CI, "check.py --static", "check.py --static || true", "Every static check run` changed"),
        (CI, "package, audit, strength]", "package, strength]", "lost `audit`"),
        (
            CI,
            "@3d3c42e5aac5ba805825da76410c181273ba90b1",
            "@main",
            "actions/checkout uses` changed",
        ),
        (CI, 'UV_VERSION: "0.14.0"', 'UV_VERSION: "0.15.0"', "from `0.14.0` to `0.15.0`"),
        (RULES, "LARGEST_BOUND = 10_000_000", "LARGEST_BOUND = 9", "`LARGEST_BOUND` changed"),
        (RULES, "import annotations\n", "import annotations\nimport x\n", "added"),
        (RULES, "import annotations\n", "import annotations\n\n(\n", "cannot be read"),
        (TESTS, "def test_", "def check_", "removed"),
        (TESTS, "LAST", "del LAST\n", "added"),
        (APPROVED, "LAST", 'globals()["test_a"] = None\n', "added"),
        ("tools/tests/examples/bad.txt", "while", "for", "bad.txt: changed"),
        ("CODEOWNERS", "@", "@someone @", "CODEOWNERS: changed"),
        (CODE, '"""\n', '"""\nimport os  # noqa: F401\n', "switches a check off"),
        (".gitignore", "build/", "build/\nflight/", f"{CODE}: ruff does not check this file"),
        (LOCK, 'name = "ruff"\nversion = "', 'name = "ruff"\nversion = "9', "`ruff`, which the"),
        (
            LOCK,
            'name = "numpy"\nversion = "2.1"\nsource = { registry = "https://pypi.org/simple" }',
            'name = "numpy"\nversion = "2.1"\nsource = { git = "https://example.org/numpy" }',
            "now comes from `git https://example.org/numpy`",
        ),
        (LOCK, "https://files.pythonhosted.org/numpy", "https://example.org/numpy", "example.org"),
        (LOCK, "[[package]]", "[[package", "cannot be read"),
        (LOCK, 'name = "ruff"\n', "", "cannot be read"),
        (LOCK, '{ registry = "https://pypi.org/simple" }', '"x"', "cannot be read"),
        (LOCK, '{ name = "pytest-timeout" }, ', "", "`pact`, which the checks use, changed"),
        (LOCK, "P7D", "P0D", "exclude-newer-span` changed"),
        (SETTINGS, SIBLING, SIBLING.replace("true", "false"), "from `True` to `False`"),
    ],
)
def test_a_change_to_the_checks_is_reported(path: str, old: str, new: str, said: str) -> None:
    found = [line for line in edit(path, old, new) if said in line]
    assert found


@pytest.mark.parametrize(
    ("path", "old", "new"),
    [
        (SETTINGS, "[tool.uv]", '[project.scripts]\npact-fly = "pact.flight:main"\n[tool.uv]'),
        (PACKAGE, '"numpy>=2.4"', '"numpy>=2.5",\n    "scipy>=1.17"'),
        (PACKAGE, '    "structlog",\n]', "]"),
        (PACKAGE, UNUSED, ""),
        (CODE, '"""\n', '"""\nTEXT = "write # noqa to hide it"\n'),
        (".gitignore", "build/", "build/\n*.log"),
        (LOCK, 'name = "numpy"\nversion = "2.1"', 'name = "numpy"\nversion = "2.2"'),
        (LOCK, "2026-12-18", "2027-01-18"),
        (LOCK, "revision = 3", "revision = 5"),
        (LOCK, 'name = "torch"\nversion = "2.1"', 'name = "torch"\nversion = "2.2"'),
    ],
)
def test_ordinary_changes_are_not_reported(path: str, old: str, new: str) -> None:
    assert edit(path, old, new) == []


@pytest.mark.parametrize("path", [SETTINGS, CONTRACT, CI])
def test_no_setting_can_disappear_unnoticed(path: str) -> None:
    read = guard.tool_settings if path == SETTINGS else guard.yaml_settings
    settings = read(FILES[path])
    silent = [
        " ".join(key)
        for key in settings
        if not list(guard.compare(settings, {k: v for k, v in settings.items() if k != key}))
    ]
    assert settings
    assert silent == []


@pytest.mark.parametrize("path", [CONTRACT, CI, RULES, TESTS, APPROVED, "CODEOWNERS"])
def test_a_removed_file_is_reported(path: str) -> None:
    left = {name: content for name, content in FILES.items() if name != path}
    assert f"{path}: was removed" in guard.problems(FILES, left)


@pytest.mark.parametrize(
    ("path", "content", "said"),
    [
        ("packages/flight/ruff.toml", 'exclude = ["src"]', "can override"),
        ("packages/flight/tests/conftest.py", "", "can override"),
        ("uv.toml", "", "can override"),
        (".pyrefly.toml", "", "can override"),
        ("Pytest.ini", "", "to Windows"),
        ("packages/flight/tests/Conftest.py", "", "to Windows"),
        ("packages/flight/PyProject.toml", "[tool.ruff]", "to Windows"),
        ("packages/flight/.gitattributes", "", "was added"),
        ("packages/flight/src/pact/flight/secret.PY", "", "the checks do not read"),
        ("packages/flight/src/pact/flight/tests/logic.py", "", "would take for a test"),
        ("packages/new/pyproject.toml", "[tool.ruff.lint]\nselect = []", "select` was added"),
        ("packages/new/pyproject.toml", "[tool.ruff]", "`tool ruff` was added"),
        ("packages/new/pyproject.toml", '[project.scripts]\nruff = "x:y"', "scripts ruff` was"),
        (
            "packages/new/pyproject.toml",
            '[project.entry-points.pytest11]\nx = "y"',
            "pytest11 x` was added",
        ),
        (".github/workflows/other.yml", "jobs: {}", "was added"),
        (".github/CODEOWNERS", "", "was added"),
        (".githooks/pre-push", "", "was added"),
        (".claude/settings.json", "{}", "was added"),
        ("docs/decisions/safety.toml", "", "was added"),
        ("docs/vocabulary.toml", "", "was added"),
        ("packages/flight/CLAUDE.md", "", "was added"),
        ("packages/new/src/pact/new/units.py", "", "was added"),
        ("tools/codecheck/__init__.py", "", "was added"),
        ("tools/subprocess.py", "", "was added"),
        ("tools/tests/test_new.py", "", "was added"),
        ("packages/flight/src/sitecustomize.py", "", "the checks do not read"),
        ("packages/flight/extra.py", "", "the checks do not read"),
        ("packages/flight/src/pact/flight/hello.pyi", "", "`.pyi` file"),
        ("packages/flight/src/pact/flight/fast.so", "", "`.so` file"),
        ("packages/flight/src/pact/flight/x.py", guard.LINK + "docs/x", "is a link"),
        ("packages/flight/src/pact/flight/build/new.py", "", "ruff does not check this file"),
    ],
)
def test_a_new_file_that_could_affect_the_checks_is_reported(
    path: str, content: str, said: str
) -> None:
    found = guard.problems(FILES, FILES | {path: content})
    assert any(line.startswith(path) and said in line for line in found)


@pytest.mark.parametrize(
    ("path", "content"),
    [
        ("packages/new/src/pact/new/core.py", "X = 1\n"),
        ("packages/new/tests/test_core.py", "X = 1\n"),
        ("tests/acceptance/test_new.py", "X = 1\n"),
        ("docs/new.md", "New\n"),
    ],
)
def test_an_ordinary_new_file_is_not_reported(path: str, content: str) -> None:
    assert guard.problems(FILES, FILES | {path: content}) == []


def run(folder: Path, *arguments: str) -> None:
    identity = ["-c", "user.name=x", "-c", "user.email=x@example.org"]
    subprocess.run(["git", *identity, *arguments], cwd=folder, check=True, capture_output=True)


def test_a_commit_is_read_with_its_links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "a.txt").write_bytes(b"one\r\ntwo\n")
    (tmp_path / "target").write_text("b.txt", encoding="utf-8")
    run(tmp_path, "init", "--quiet")
    run(tmp_path, "add", "a.txt")
    blob = subprocess.check_output(
        ["git", "hash-object", "-w", "target"], cwd=tmp_path, text=True
    ).strip()
    run(tmp_path, "update-index", "--add", "--cacheinfo", f"120000,{blob},link.py")
    run(tmp_path, "update-index", "--add", "--cacheinfo", f"160000,{blob},other")
    run(tmp_path, "commit", "--quiet", "--message", "x")
    monkeypatch.chdir(tmp_path)
    assert guard.at_commit("HEAD") == {
        "a.txt": "one\ntwo\n",
        "link.py": guard.LINK + blob,
        "other": guard.LINK + blob,
    }


@pytest.mark.parametrize(("login", "code"), [("", 1), ("someone", 1), ("Hybrinter", 0)])
def test_only_an_approver_can_accept_a_change(
    login: str, code: int, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    contract = FILES[CONTRACT]
    weaker = contract.replace("max_changed_lines: 600", "max_changed_lines: 900")
    # The pull request also tries to make its author an approver.
    weaker = weaker.replace("approvers: [", "approvers: [someone, ")
    versions = {"old": FILES, "new": FILES | {CONTRACT: weaker}}
    monkeypatch.setattr(guard, "git", Mock(return_value=b"old\n"))
    monkeypatch.setattr(guard, "at_commit", versions.__getitem__)
    assert guard.main(["main", "new", "--labeled-by", login]) == code
    printed = capsys.readouterr().out
    assert "max_changed_lines" in printed
    assert ("accepted by Hybrinter" in printed) == (code == 0)


def test_a_version_that_cannot_be_read_never_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    names = b"100644 blob 0123\tbad_\xff.txt\0"
    monkeypatch.setattr(guard, "git", Mock(return_value=names))
    monkeypatch.setattr(Path, "exists", Mock(return_value=True))
    assert guard.main([]) == 2
