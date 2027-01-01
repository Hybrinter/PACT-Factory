"""The guard must report every change to the checks, and stay quiet about other changes.

The examples edit this repository's real settings, so they also show that its rules fit them.
"""

import hashlib
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from codecheck import guard

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = "pyproject.toml"
CI = ".github/workflows/ci.yml"
RULES = "tools/codecheck/rules.py"
TESTS = "tools/tests/test_rules.py"
CODE = "packages/flight/src/pact/flight/hello.py"
PACKAGE = "packages/flight/pyproject.toml"
UNUSED = "DEP002" + (ROOT / PACKAGE).read_text(encoding="utf-8").partition("DEP002")[2]
BOOK = "config/books/flight_settings.json"
RECORDS = "packages/common/src/pact/common/contracts/configuration.py"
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
READ = (SETTINGS, CI, RULES, TESTS, CODE, PACKAGE, APPROVED, ".gitignore", "CODEOWNERS")
FILES = {path: (ROOT / path).read_text(encoding="utf-8") for path in READ} | {
    "tools/tests/examples/bad.txt": "while True: ...\n",
    LOCK: LOCKED,
}


def problems(old: guard.Files, new: guard.Files) -> list[str]:
    return [str(change) for change in guard.changes(old, new)]


def edit(path: str, old: str, new: str) -> list[str]:
    """Report what the guard says after one replacement in one file. LAST stands for its end."""
    before = FILES[path]
    after = before + new if old == "LAST" else before.replace(old, new, 1)
    assert after != before
    return problems(FILES, FILES | {path: after})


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
        (SETTINGS, 'approvers = ["Hybrinter"]', 'approvers = ["Hybrinter", "someone"]', "someone"),
        (SETTINGS, "    '#\\s*type:\\s*ignore',\n", "", "forbid_added` lost"),
        (SETTINGS, 'ignore-words = "docs/spelling.txt"', "", "ignore-words` was removed"),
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
        (CI, "package, audit, strength, deep]", "package, strength, deep]", "lost `audit`"),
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


@pytest.mark.parametrize("path", [SETTINGS, CI])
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


@pytest.mark.parametrize("path", [CI, RULES, TESTS, APPROVED, "CODEOWNERS"])
def test_a_removed_file_is_reported(path: str) -> None:
    left = {name: content for name, content in FILES.items() if name != path}
    assert f"{path}: was removed" in problems(FILES, left)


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
        ("docs/spelling.txt", "indx\n", "was added"),
        ("tests/acceptance/test_new.py", "X = 1\n", "was added"),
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
    found = problems(FILES, FILES | {path: content})
    assert any(line.startswith(path) and said in line for line in found)


@pytest.mark.parametrize(
    ("path", "content"),
    [
        ("packages/new/src/pact/new/core.py", "X = 1\n"),
        ("packages/new/tests/test_core.py", "X = 1\n"),
        ("docs/new.md", "New\n"),
    ],
)
def test_an_ordinary_new_file_is_not_reported(path: str, content: str) -> None:
    assert problems(FILES, FILES | {path: content}) == []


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
    assert guard.texts(guard.contents("HEAD")) == {
        "a.txt": "one\ntwo\n",
        "link.py": guard.LINK + blob,
        "other": guard.LINK + blob,
    }


MIXED = "docs/decisions/data.toml"
PAYLOAD = "hardware/payload.toml"
CARRIER = "hardware/carrier.toml"
FACILITY = "hardware/facility.toml"
UNIT = "packages/common/src/pact/common/contracts/units.py"


@pytest.mark.parametrize(
    ("path", "old", "new", "guards"),
    [
        (RULES, "a", "b", ["checker-guard"]),
        ("AGENTS.md", "a", "b", ["checker-guard"]),
        (MIXED, "a", "b", ["decision-guard"]),
        (MIXED, None, "b", ["decision-guard"]),
        (MIXED, "a", None, ["decision-guard"]),
        ("docs/decisions/notes.md", None, "b", ["checker-guard"]),
        ("docs/decisions/conftest.py", None, "", ["checker-guard"] * 3),
        ("docs/decisions/a.toml", None, guard.LINK + "x", ["decision-guard", "checker-guard"]),
        (guard.WORDS, "a", "b", ["vocabulary-guard"]),
        (guard.SPELLING, None, "indx\n", ["vocabulary-guard"]),
        (guard.SPELLING, "indx\n", "indx\nswir\n", ["vocabulary-guard"]),
        (UNIT, "a", "b", ["unit-guard"]),
        (UNIT, "", "import os  # noqa: F401", ["unit-guard", "checker-guard"]),
        ("packages/new/src/pact/new/units.py", None, "", ["checker-guard"]),
        (BOOK, '{"a": 1}', '{"a": 2}', ["settings-guard"]),
        (BOOK, None, '{"a": 1}', ["settings-guard"]),
        (BOOK, '{"a": 1}', None, ["settings-guard"]),
        ("config/new.json", None, "{}", ["settings-guard"]),
        ("config/books/fixed_values.json", None, "{}", ["settings-guard"]),
        (RECORDS, "a", "b", ["settings-guard"]),
        ("packages/common/src/pact/common/settings_file.py", "a", "b", ["settings-guard"]),
        ("packages/common/src/pact/common/fixed_values.py", "a", "b", ["settings-guard"]),
        (APPROVED, None, "a", ["acceptance-guard"]),
        (APPROVED, "a", "b", ["acceptance-guard"]),
        (APPROVED, "a", None, ["acceptance-guard"]),
        (APPROVED, "", "import os  # noqa: F401", ["acceptance-guard", "checker-guard"]),
        ("config/cards/flight-1a2b3c4d.json", None, "{}", ["flight-card-guard"]),
        ("config/cards/flight-1a2b3c4d.json", "{}", None, ["flight-card-guard"]),
        ("config/cards/a.py", None, "", ["flight-card-guard", "checker-guard"]),
        ("config/cards/log.toml", None, "", []),
        ("config/cards/log.toml", None, "[", ["flight-card-guard"]),
        ("packages/ground/src/pact/ground/readiness.py", "a", "b", ["checker-guard"]),
        (PAYLOAD, None, "[a]\n", ["hardware-guard"]),
        (PAYLOAD, "[a]", "[a", ["hardware-guard"]),
        (PAYLOAD, "[a]", None, ["hardware-guard"]),
        (CARRIER, "[a]", "[b]", ["carrier-guard"] * 2),
        (FACILITY, None, "[a]\n", ["facility-guard"]),
        (FACILITY, "[a]", "[b]", ["facility-guard"] * 2),
        (FACILITY, "[a]", None, ["facility-guard"]),
        ("hardware/notes.md", None, "", ["checker-guard"]),
        ("hardware/a/payload.toml", None, "", ["checker-guard"]),
        (CODE, "a", "b", []),
    ],
)
def test_every_change_has_the_right_guard(
    path: str, old: str | None, new: str | None, guards: list[str]
) -> None:
    banned = {"#.*noqa"}
    assert [c.guard.name for c in guard.file_changes(path, old, new, banned)] == guards


@pytest.mark.parametrize(
    ("path", "old", "new", "names"),
    [
        (MIXED, "[DAT-001]\na = 1\n[DAT-002]\n", "[DAT-001]\na = 2\n[DAT-003]\n", "123"),
        (MIXED, "[DAT-001]", "[DAT-001", ["DAT-001"]),
        (MIXED, "[DAT-001]", "# x\n[DAT-001]", ["data.toml"]),
        (
            guard.WORDS,
            "[stow]\nretired = ['park', 'rest']",
            "[stow]\nretired = ['park']",
            ["stow", "rest (no longer retired)"],
        ),
        (guard.SPELLING, "indx\n", "indx\nswir\n", ["swir (spelling)"]),
        (UNIT, "class A: ...", "if x:\n    class B: ...\nclass A: ...", ["B"]),
        (UNIT, "type Unitless = float", "type Unitless = int", ["Unitless"]),
        (RULES, "a = 1", "a = 2", ["rules.py"]),
        (
            BOOK,
            '{"x": {"a": {"value": 1}}, "b": 2}',
            '{"x": {"a": {"value": 2}}, "b": 2, "c": 3}',
            ["flight.c", "flight.x.a"],
        ),
        (BOOK, '{"a": 1}', '{"a":1}', ["flight_settings.json"]),
        (BOOK, '{"a": 1}', '{"a": ', ["flight.a"]),
        (RECORDS, "class A: ...", "class A:\n    x = 1", ["A"]),
        (PAYLOAD, "[a]\n[a.b]\nvalue = 1", "[a]\n[a.b]\nvalue = 2\n[c]", ["a.b", "c"]),
        (CARRIER, "[a]", "# x\n[a]", ["carrier.toml"]),
        (FACILITY, "[a]\n[a.b]\nvalue = 1", "[a]\n[a.b]\nvalue = 2\n[c]", ["a.b", "c"]),
        (FACILITY, "[a]", "# x\n[a]", ["facility.toml"]),
    ],
)
def test_changes_are_named_as_the_owner_knows_them(
    path: str, old: str, new: str, names: list[str] | str
) -> None:
    before, after = {path: old}, {path: new}
    found = list(guard.file_changes(path, old, new, set()))
    expected = [f"DAT-00{number}" for number in names] if isinstance(names, str) else names
    assert guard.summary(found[0].guard, found, before, after) == expected


SETTING: dict[str, object] = {
    "value": 15,
    "unit": "s",
    "status": "provisional",
    "source": "simulated: docs/x.md",
    "reason": "not recorded",
}


@pytest.mark.parametrize(
    ("edit", "said"),
    [
        (
            {"value": 18},
            "changed from `15` s to `18` s, but its source is still `simulated: docs/x.md`",
        ),
        ({"value": 18, "source": "measured: y"}, "changed from `15` s to `18` s, has another"),
        ({"value": 15.0}, "changed from `15` s to `15.0` s"),
        ({"unit": "deg"}, "changed from `15` s to `15` deg"),
        (
            {"status": "settled"},
            "was provisional and is now settled, with the source `simulated: docs/x.md`",
        ),
        ({"status": "open"}, "was provisional and is now open"),
        ({"bench_value": 3}, "is tested with `3` s instead of `None` s"),
        ({"reason": "It worked."}, "has another `reason`"),
    ],
)
def test_a_changed_setting_is_shown_with_what_counts(edit: dict[str, object], said: str) -> None:
    old, new = {"t": {"a": SETTING, "b": SETTING}}, {"t": {"a": SETTING | edit, "b": SETTING}}
    found = list(guard.file_changes(BOOK, json.dumps(old), json.dumps(new), set()))
    assert [change.guard.name for change in found] == ["settings-guard"]
    assert f"`flight.t.a` {said}" in str(found[0])


def test_a_flight_settings_book_keeps_its_short_name_in_reports() -> None:
    old, new = {"t": {"a": SETTING}}, {"t": {"a": SETTING | {"value": 20}}}
    path = "config/books/flight_settings.json"
    found = list(guard.file_changes(path, json.dumps(old), json.dumps(new), set()))
    assert [change.guard.name for change in found] == ["settings-guard"]
    assert "`flight.t.a`" in found[0].said
    assert "flight_settings." not in found[0].said


PART = '[a]\nstatus = "settled"\nsource = "datasheet: x"\n[a.b]\nunit = "V"\n'


@pytest.mark.parametrize(
    ("old", "new", "said"),
    [
        ("value = 1", "value = 2", "`a.b` changed from `1` V to `2` V, but its source is still"),
        (
            "value = 1",
            'value = 2\nsource = "owner: y"',
            "from `1` V to `2` V, has another `source`",
        ),
        ("min = 1\nmax = 2", "min = 1\nmax = 3", "`a.b` changed from `1` to `2` V to `1` to `3` V"),
        ("value = 1", 'value = 1\nconflict = "HAR-1"', "names the conflict `HAR-1` instead of"),
        ("value = 1", "value = 1\n[a.c]\nvalue = 3", "`a.c` was added as `3`, as certain as"),
        ("value = 1", "value = 1\n[c]\nstatus = 'open'", "`c` was added, open"),
        ("value = 71", "withheld = true", "`a.b` is withheld, so look at the file itself"),
    ],
)
def test_a_changed_fact_is_shown_with_what_counts(old: str, new: str, said: str) -> None:
    found = [str(one) for one in guard.file_changes(PAYLOAD, PART + old, PART + new, set())]
    assert len(found) == 1
    assert said in found[0]
    assert "71" not in found[0]


def test_the_owner_sees_what_exceeds_the_carrier() -> None:
    text = '[a]\n[a.b]\nwithin = "hardware/carrier.toml#c.d"\nconflict = "HAR-017"\n'
    for kind, path in (
        (guard.HARDWARE, PAYLOAD),
        (guard.CARRIER, CARRIER),
        (guard.FACILITY, FACILITY),
    ):
        found = [guard.Change(kind, path, "changed", whole=True)]
        said = guard.explain(kind, found, "0" * 40, {PAYLOAD: text})
        assert "note: a.b exceeds hardware/carrier.toml#c.d: HAR-017" in said
        assert "note:" not in guard.explain(kind, found, "0" * 40, {PAYLOAD: "["})


def test_a_changed_facility_fact_shows_inherited_source_and_hides_withheld() -> None:
    changed = [
        str(one)
        for one in guard.file_changes(FACILITY, PART + "value = 1", PART + "value = 2", set())
    ]
    assert len(changed) == 1
    assert "`a.b` changed from `1` V to `2` V, but its source is still `datasheet: x`" in changed[0]
    secret = [
        str(one)
        for one in guard.file_changes(
            FACILITY, PART + "value = 71", PART + "withheld = true", set()
        )
    ]
    assert len(secret) == 1
    assert "`a.b` is withheld, so look at the file itself" in secret[0]
    assert "71" not in secret[0]


@pytest.mark.parametrize(
    ("old", "new", "said"),
    [
        ({}, {"a": SETTING}, "`flight.a` was added as `15` s, provisional"),
        ({"a": SETTING}, {}, "`flight.a` was removed"),
        ({"a": 1}, {"a": True}, "`flight.a` changed from `1` to `True`"),
        ({"a": SETTING}, {"a": SETTING}, "changed"),
        ({"a": SETTING}, [], "cannot be read"),
    ],
)
def test_a_setting_that_comes_or_goes_is_shown(old: object, new: object, said: str) -> None:
    text = json.dumps(new, indent=1)
    found = [str(change) for change in guard.file_changes(BOOK, json.dumps(old), text, set())]
    assert len(found) == 1
    assert said in found[0]


def test_the_owner_sees_how_many_settled_values_are_weak() -> None:
    content = {
        "a": SETTING | {"status": "settled"},
        "b": {"c": SETTING | {"status": "settled", "source": "assumed"}},
        "d": SETTING | {"status": "settled", "source": "owner: yes"},
        "e": SETTING,
        "f": 1,
    }
    ground = "config/books/ground_settings.json"
    training = "config/books/training_settings.json"
    files = {BOOK: json.dumps(content), ground: "{", training: "{}"}
    found = [guard.Change(guard.CONFIG, BOOK, "changed", whole=True)]
    said = guard.explain(guard.CONFIG, found, "0" * 40, files)
    assert "2 of 3 settled values rest on a guess or a simulation: `a`, `b.c`" in said
    assert said.count("rest on") == 1
    found = [guard.Change(guard.DECISION, "x", "changed", whole=True)]
    assert "rest on" not in guard.explain(guard.DECISION, found, "0" * 40, files)


@pytest.mark.parametrize(
    ("old", "new", "said"),
    [
        ("A = 1", "A = 2", ["number in code `A` changed from `1` to `2`"]),
        ("A: float = 0.5", "", ["number in code `A` was removed"]),
        (
            "",
            "A = B = Seconds(21 * 24)",
            ["number in code `A` was added", "number in code `B` was added"],
        ),
        ("", "A = {'x': 1.5}", ["number in code `A` was added"]),
        ("A = 1", "\nA = 1  # moved", []),
        ("", "A = 'text'\nB = True\nC: int\ndef f():\n    x = 1", []),
        ("A = 1", "A = (", ["number in code `A` was removed"]),
    ],
)
def test_a_named_number_in_code_is_reported(old: str, new: str, said: list[str]) -> None:
    found = list(guard.file_changes(CODE, old, new, set()))
    assert [text for text in said if text not in "\n".join(map(str, found))] == []
    assert [change.guard.name for change in found] == ["settings-guard"] * len(said)
    names = guard.summary(guard.CONFIG, found, {CODE: old}, {CODE: new})
    assert names == [f"{text.split('`')[1]} (number in code)" for text in said]


@pytest.mark.parametrize("path", ["packages/bench/src/pact/bench/a.py", "tests/test_a.py"])
def test_numbers_of_the_bench_and_of_tests_are_not_reported(path: str) -> None:
    assert list(guard.file_changes(path, "", "A = 1", set())) == []


def test_a_file_that_was_skipped_before_is_not_reported_again() -> None:
    old = FILES | {"packages/flight/src/pact/flight/build/old.py": ""}
    assert problems(old, old | {"docs/new.md": ""}) == []


MINIMAL_POLICY = '[tool.codecheck]\nforbid_added = ["#.*noqa"]\n'


def test_the_changes_are_listed_by_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run(tmp_path, "init", "--quiet", "--initial-branch", "main")
    (tmp_path / "docs/decisions").mkdir(parents=True)
    (tmp_path / "tools").mkdir()
    (tmp_path / MIXED).write_text("[DAT-001]\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(MINIMAL_POLICY, encoding="utf-8")
    run(tmp_path, "add", "-A")
    run(tmp_path, "commit", "--quiet", "--message", "x")
    monkeypatch.chdir(tmp_path)
    assert guard.main(["main"]) == 0
    (tmp_path / MIXED).write_text("[DAT-002]\n", encoding="utf-8")
    (tmp_path / "tools/new.py").write_text("", encoding="utf-8")
    run(tmp_path, "add", "-A")
    capsys.readouterr()
    assert guard.main(["main"]) == 1
    printed = capsys.readouterr().out
    assert "label `checker-change`" in printed
    assert "label `decision-change`" in printed
    assert "unit-guard" not in printed
    for command in [line.split("to undo: ")[1] for line in printed.splitlines() if "git" in line]:
        subprocess.run(command.split(), cwd=tmp_path, check=True)
    assert guard.main(["main"]) == 0


def test_the_owner_sees_the_digest_of_a_new_card() -> None:
    (change,) = guard.file_changes("config/cards/flight-44136fa3.json", None, "{}", set())
    assert change.said.endswith(hashlib.sha256(b"{}").hexdigest())


def test_a_card_that_is_not_ready_fails_here_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "pyproject.toml").write_text(MINIMAL_POLICY, encoding="utf-8")
    run(tmp_path, "init", "--quiet", "--initial-branch", "main")
    run(tmp_path, "add", "-A")
    run(tmp_path, "commit", "--quiet", "--message", "x")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config/cards").mkdir(parents=True)
    (tmp_path / "config/cards/log.toml").touch()
    assert guard.main(["main"]) == 1
    assert "no label accepts these:\n  config/cards/ exists only" in capsys.readouterr().out
    assert guard.main(["--report", "main"]) == 1
    assert "no label accepts these:\n  config/cards/ exists only" in capsys.readouterr().out


def test_report_mode_lists_needed_labels_as_notes_without_failing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    run(tmp_path, "init", "--quiet", "--initial-branch", "main")
    (tmp_path / "docs/decisions").mkdir(parents=True)
    (tmp_path / MIXED).write_text("[DAT-001]\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(MINIMAL_POLICY, encoding="utf-8")
    run(tmp_path, "add", "-A")
    run(tmp_path, "commit", "--quiet", "--message", "x")
    monkeypatch.chdir(tmp_path)
    (tmp_path / MIXED).write_text("[DAT-002]\n", encoding="utf-8")
    assert guard.main(["--report", "main"]) == 0
    printed = capsys.readouterr().out
    assert "note: needs label `decision-change`: DAT-001, DAT-002" in printed
    assert guard.main(["main"]) == 1


def test_policy_reads_pyproject_and_fails_closed() -> None:
    assert guard.policy({SETTINGS: MINIMAL_POLICY}, "forbid_added") == {"#.*noqa"}
    for empty in (
        {SETTINGS: ""},
        {SETTINGS: "[tool.codecheck]\nforbid_added = []\n"},
        {SETTINGS: "[tool.codecheck]\n"},
    ):
        with pytest.raises(ValueError, match="forbid_added"):
            guard.policy(empty, "forbid_added")


def test_a_version_that_cannot_be_read_never_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    names = b"100644 blob 0123\tbad_\xff.txt\0"
    monkeypatch.setattr(guard, "git", Mock(return_value=names))
    monkeypatch.setattr(Path, "exists", Mock(return_value=True))
    assert guard.main([]) == 2
    assert guard.main(["--report"]) == 2
