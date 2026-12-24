"""The guard must report every way to weaken a check, and stay quiet about other changes.

The examples edit this repository's real settings, so they also show that its rules fit them.
"""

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
FILES = {
    path: (ROOT / path).read_text(encoding="utf-8")
    for path in (SETTINGS, CONTRACT, CI, RULES, TESTS, CODE, ".gitignore", "CODEOWNERS")
} | {"tools/tests/examples/bad.txt": "while True: ...\n"}


def edit(path: str, old: str, new: str) -> list[str]:
    """Report what the guard says after one replacement in one file."""
    assert old in FILES[path]
    return guard.problems(FILES, FILES | {path: FILES[path].replace(old, new, 1)})


@pytest.mark.parametrize(
    ("path", "old", "new", "said"),
    [
        (SETTINGS, 'select = ["ALL"]', 'select = ["E"]', "lost `ALL`"),
        (SETTINGS, '    "CPY",', '    "CPY",\n    "ANN",', "gained `ANN`"),
        (SETTINGS, '    "INP001", # scripts', '    "D", "INP001", # scripts', "gained `D`"),
        (SETTINGS, "line-length = 100", "line-length = 120", "from `100` to `120`"),
        (SETTINGS, "max-complexity = 15", "max-complexity = 40", "from `15` to `40`"),
        (SETTINGS, "max-complexity = 15", "", "max-complexity` was removed"),
        (SETTINGS, "fail_under = 90", "fail_under = 89.5", "from `90` to `89.5`"),
        (SETTINGS, 'omit = ["*/tests/*"]', 'omit = ["*/tests/*", "*/io/*"]', "gained `*/io/*`"),
        (SETTINGS, '"@(typing', '"def ",\n    "@(typing', "gained `def `"),
        (SETTINGS, "branch = true", "branch = false", "from `True` to `False`"),
        (SETTINGS, 'filterwarnings = ["error"]', "filterwarnings = []", "filterwarnings"),
        (SETTINGS, '"-ra"', '"-ra", "--ignore=packages"', "pytest addopts"),
        (SETTINGS, '["packages", "tests", "tools"]', '["packages"]', "lost `tests`, `tools`"),
        (SETTINGS, 'preset = "strict"', 'preset = "basic"', "from `strict` to `basic`"),
        (SETTINGS, 'non-exhaustive-match = "error"', "", "non-exhaustive-match` was removed"),
        (SETTINGS, 'unused-type-ignore = "error"', 'bad-return = "ignore"', "bad-return"),
        (SETTINGS, 'skip = "uv.lock', 'skip = "packages,uv.lock', "gained `packages`"),
        (SETTINGS, '"jax", ', "", "lost `jax`"),
        (SETTINGS, "[tool.ruff.lint]", "[tool.ruff.lint]\npreview = false", "preview` was added"),
        (SETTINGS, "[tool.ruff]", '[tool.ruff]\nexclude = ["packages/flight"]', "ruff exclude"),
        (SETTINGS, "[tool.ruff]", "[tool.ruff", "cannot be read"),
        (CONTRACT, "  - {id: rules,", "  - {id: other,", "`checks rules` was removed"),
        (CONTRACT, 'run: "pyrefly check"', 'run: "true"', "from `pyrefly check` to `true`"),
        (CONTRACT, 'run: "codespell"', 'run: "codespell", required: false', "required` was added"),
        (CONTRACT, '  - "tools/**"', '  - "tool/**"', "lost `tools/**`"),
        (CONTRACT, "  - '#\\s*type:\\s*ignore'\n", "", "forbid_added` lost"),
        (CONTRACT, "max_changed_lines: 600", "max_changed_lines: 900", "from `600` to `900`"),
        (CONTRACT, "needs: [static, property]", "needs: [static]", "`automerge` changed"),
        (CONTRACT, "approvers: [", "approvers: [someone, ", "`approvers` changed"),
        (CONTRACT, "landing: approve", "landing: auto", "from `approve` to `auto`"),
        (CI, "      - name: Types\n", "      - name: Typing\n", "Types` was removed"),
        (CI, "run: uv run codespell", "run: uv run codespell || true", "Spelling run` changed"),
        (
            CI,
            "      - name: Types\n",
            "      - name: Types\n        continue-on-error: true\n",
            "continue-on-error` was added",
        ),
        (CI, "package, audit, strength]", "package, strength]", "lost `audit`"),
        (CI, "  pull_request:\n", "", "pull_request` was removed"),
        (RULES, "LARGEST_BOUND = 10_000_000", "LARGEST_BOUND = 10**12", "nothing here can tell"),
        (TESTS, "def test_", "def check_", "changed or was removed"),
        ("tools/tests/examples/bad.txt", "while", "for", "bad.txt: changed"),
        ("CODEOWNERS", "@", "@someone @", "nothing here can tell"),
        (CODE, '"""\n', '"""\nimport os  # noqa: F401\n', "switches a check off"),
        (".gitignore", "build/", "build/\nflight/", f"{CODE}: ruff does not check this file"),
    ],
)
def test_a_weaker_check_is_reported(path: str, old: str, new: str, said: str) -> None:
    assert said in "\n".join(edit(path, old, new))


@pytest.mark.parametrize(
    ("path", "old", "new"),
    [
        (SETTINGS, '    "CPY",    # no copyright header has been chosen\n', ""),
        (SETTINGS, "max-complexity = 15", "max-complexity = 10"),
        (SETTINGS, "fail_under = 90", "fail_under = 95"),
        (SETTINGS, '["jax", ', '["jax", "keras", '),
        (SETTINGS, '"ruff>=0.16"', '"ruff>=0.17"'),
        (CONTRACT, "timeout: 10m", "timeout: 20m"),
        (CONTRACT, "max_changed_lines: 600", "max_changed_lines: 500"),
        (CONTRACT, "checks:\n", 'checks:\n  - {id: new, kind: static, run: "new"}\n'),
        (CONTRACT, "protected:\n", 'protected:\n  - "docs/**"\n'),
        (CI, "      - name: Types\n", "      - name: New\n        run: new\n      - name: Types\n"),
        (CI, "@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1", "@0123456789 # v8"),
        (CI, 'UV_VERSION: "0.14.0"', 'UV_VERSION: "0.15.0"'),
        (TESTS, '"""\n', '"""\n\nNEW = 1\n'),
        (CODE, '"""\n', '"""\nTEXT = "write # noqa to hide it"\n'),
        (".gitignore", "build/", "build/\n*.log"),
    ],
)
def test_other_changes_are_not_reported(path: str, old: str, new: str) -> None:
    assert edit(path, old, new) == []


def test_the_list_of_powerful_calls_may_only_grow() -> None:
    old, new = "powerful = [", 'powerful = ["pact.flight.example.Gimbal.move", '
    assert edit(SETTINGS, old, new) == []
    longer = FILES | {SETTINGS: FILES[SETTINGS].replace(old, new)}
    assert "powerful` lost `pact.flight.example" in str(guard.problems(longer, FILES))


@pytest.mark.parametrize(("path", "kind"), [(SETTINGS, "pyproject.toml"), (CONTRACT, "contract")])
def test_no_setting_can_disappear_unless_that_is_known_to_be_harmless(path: str, kind: str) -> None:
    read = guard.tool_settings if path == SETTINGS else guard.yaml_settings
    settings = read(FILES[path])
    silent = {
        " ".join(key)
        for key in settings
        if not list(guard.compare(kind, settings, {k: v for k, v in settings.items() if k != key}))
    }
    harmless = {guard.Rule.ANY, guard.Rule.SHRINK}
    allowed = [name for name, rule in guard.RULES[kind].items() if rule in harmless]
    assert [s for s in silent if not any(guard.matches(tuple(s.split()), a) for a in allowed)] == []


@pytest.mark.parametrize("path", [SETTINGS, CONTRACT, CI, RULES, TESTS, "CODEOWNERS"])
def test_a_removed_file_is_reported(path: str) -> None:
    left = {name: content for name, content in FILES.items() if name != path}
    assert f"{path}: was removed" in guard.problems(FILES, left)


@pytest.mark.parametrize(
    ("path", "content", "said"),
    [
        ("packages/flight/ruff.toml", 'exclude = ["src"]', "can override"),
        ("packages/flight/tests/conftest.py", "", "can override"),
        ("packages/new/pyproject.toml", '[tool.ruff]\nignore-init = "x"', "ruff ignore-init"),
        (".github/workflows/other.yml", "jobs: {}", "a new workflow"),
        (".github/CODEOWNERS", "", "nothing here can tell"),
        ("packages/flight/src/pact/flight/build/new.py", "", "ruff does not check this file"),
    ],
)
def test_a_new_file_that_weakens_a_check_is_reported(path: str, content: str, said: str) -> None:
    found = guard.problems(FILES, FILES | {path: content})
    assert any(line.startswith(path) and said in line for line in found)


@pytest.mark.parametrize(
    ("path", "content"),
    [
        ("packages/new/pyproject.toml", '[project]\nname = "x"\n[tool.deptry]\n'),
        ("packages/new/src/pact/new/core.py", "X = 1\n"),
        ("tools/codecheck/new.py", "X = 1\n"),
        ("tools/tests/test_new.py", "X = 1\n"),
    ],
)
def test_an_ordinary_new_file_is_not_reported(path: str, content: str) -> None:
    assert guard.problems(FILES, FILES | {path: content}) == []


@pytest.mark.parametrize(("login", "code"), [("", 1), ("someone", 1), ("Hybrinter", 0)])
def test_only_an_approver_can_accept_a_weaker_check(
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
