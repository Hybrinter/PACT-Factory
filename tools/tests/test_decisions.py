"""A decision must stay short, complete and tied to code that exists."""

from pathlib import Path

import pytest

from codecheck import decisions

GOOD = {
    "title": '"Stow faces ram"',
    "status": '"settled"',
    "date": "2026-12-26",
    "decision": '"Turn to 90 degrees."',
    "why": '"It rests there."',
}
CODE = "LIMIT = 1\nother: int = 2\n\nclass Gimbal:\n    def move(self): ...\n"


type Fields = dict[str, str | None]


def fill(
    root: Path, fields: Fields | None = None, key: str = "SAF-001", file: str = "safety.toml"
) -> None:
    for name, text in {
        "packages/flight/src/pact/flight/motion.py": CODE,
        "packages/flight/src/pact/flight/__init__.py": "",
        "packages/flight/tests/test_motion.py": "def test_it(): ...\n",
    }.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    values = {
        name: value for name, value in {**GOOD, **(fields or {})}.items() if value is not None
    }
    text = f"[{key}]\n" + "".join(f"{name} = {value}\n" for name, value in values.items())
    path = root / decisions.FOLDER / file
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((path.read_text(encoding="utf-8") if path.exists() else "") + text, "utf-8")


def messages(root: Path) -> list[str]:
    return [f"{finding.rule} {finding.message}" for finding in decisions.check(root)]


@pytest.mark.parametrize(
    ("name", "exists"),
    [
        ("flight.tracking.exit_angle_deg", True),
        ("flight.name", True),
        ("flight.tracking", False),
        ("flight", False),
        ("flight.tracking.exit_angle", False),
        ("flight.name.first", False),
        ("ground.name", False),
    ],
)
def test_a_setting_that_a_decision_names_has_to_exist(
    tmp_path: Path, name: str, *, exists: bool
) -> None:
    fill(tmp_path, {"settings": f'["{name}"]'})
    (tmp_path / "config").mkdir()
    text = 'name = "undecided"\n[tracking]\nexit_angle_deg = 5\n'
    (tmp_path / "config/flight.toml").write_text(text, encoding="utf-8")
    assert messages(tmp_path) == ([] if exists else [f"LINK SAF-001: there is no setting `{name}`"])


def test_a_good_decision_passes(tmp_path: Path) -> None:
    code = ["", ".motion", ".motion.Gimbal.move", ".motion.LIMIT", ".motion.other"]
    fields: Fields = {
        "code": "[\n" + "".join(f'"pact.flight{name}",\n' for name in code) + "]",
        "tests": '["packages/flight/tests/test_motion.py::test_it"]',
        "revisit": '"SAF-001 fails."',
    }
    fill(tmp_path, fields)
    assert messages(tmp_path) == []


@pytest.mark.parametrize(("field", "limit"), decisions.LIMITS.items())
def test_every_text_has_a_limit(tmp_path: Path, field: str, limit: int) -> None:
    status = {"question": '"open"', "revisit": '"provisional"'}.get(field, '"settled"')
    fields: Fields = {"status": status}
    if field == "question":
        fields["decision"] = None
    words = ["abc"] * (limit // 4)  # with the spaces between them, one character short of the limit
    lines = [" ".join(words[start : start + 20]) for start in range(0, len(words), 20)]
    fill(tmp_path, {**fields, field: '"""\n' + "\n".join(lines) + 'd"""'})
    fill(tmp_path, {**fields, field: '"""\n' + "\n".join(lines) + 'de"""'}, "SAF-002")
    assert [message for message in messages(tmp_path) if message.startswith("LONG")] == [
        f"LONG SAF-002: `{field}` has {limit + 1} characters; {limit} are allowed"
    ]


def test_a_long_line_does_not_get_around_the_limits(tmp_path: Path) -> None:
    fill(tmp_path, {"why": f'"{"abc " * 25}"'})
    assert messages(tmp_path) == ["LONG the line is longer than 100 characters"]


@pytest.mark.parametrize(
    ("fields", "problem"),
    [
        ({"why": None}, "settled needs `why`"),
        ({"why": '" "'}, "`why` has to be text"),
        ({"notes": '"More."'}, "settled has no `notes`"),
        ({"question": '"Which?"'}, "settled has no `question`"),
        ({"status": '"open"'}, "open needs `question`"),
        ({"status": '"provisional"'}, "provisional needs `revisit`"),
        ({"status": '"done"'}, "`status` has to be one of"),
        ({"date": '"2026-12-26"'}, "write `date` as"),
        ({"code": '["pact.flight.motion.gone"]'}, "no code `pact.flight.motion.gone`"),
        (
            {"code": '["pact.flight.motion.Gimbal.stop"]'},
            "no code `pact.flight.motion.Gimbal.stop`",
        ),
        ({"code": '["pact.gone"]'}, "no code `pact.gone`"),
        ({"tests": '["packages/flight/tests/test_motion.py::test_x"]'}, "no test"),
        ({"code": '"pact.flight"'}, "`code` has to be a list"),
        ({"tests": "[1]"}, "`tests` has to be a list"),
        ({"why": '"See SAF-009."'}, "no decision SAF-009"),
    ],
)
def test_a_bad_decision_is_explained(tmp_path: Path, fields: Fields, problem: str) -> None:
    fill(tmp_path, fields)
    assert any(problem in message for message in messages(tmp_path))


def test_numbers_belong_to_the_area_and_stay_in_order(tmp_path: Path) -> None:
    fill(tmp_path, key="SAF-002")
    fill(tmp_path, key="SAF-001")
    fill(tmp_path, file="data.toml")
    assert messages(tmp_path) == [
        "SHAPE [SAF-001] write the number as DAT-001",
        "SHAPE put the decisions in order of number",
    ]


def test_notes_cannot_be_kept_beside_the_decisions(tmp_path: Path) -> None:
    fill(tmp_path)
    (tmp_path / decisions.FOLDER / "background.md").write_text("Long story.", encoding="utf-8")
    assert "belong here" in messages(tmp_path)[0]


def test_the_exit_code_says_what_was_found(tmp_path: Path) -> None:
    assert decisions.main([str(tmp_path)]) == 2
    for area, prefix in decisions.AREAS.items():
        assert decisions.main([str(tmp_path)]) == 2
        fill(tmp_path, key=f"{prefix}-001", file=f"{area}.toml")
    assert decisions.main([str(tmp_path)]) == 0
    fill(tmp_path, {"why": None}, "SAF-002")
    assert decisions.main([str(tmp_path)]) == 1
    fill(tmp_path, key="SAF-002")
    assert decisions.main([str(tmp_path)]) == 1


@pytest.mark.parametrize("area", decisions.AREAS)
def test_an_empty_area_is_refused(tmp_path: Path, area: str) -> None:
    for name, prefix in decisions.AREAS.items():
        fill(tmp_path, key=f"{prefix}-001", file=f"{name}.toml")
    path = tmp_path / decisions.FOLDER / f"{area}.toml"
    path.write_text("# Only a comment.\n", encoding="utf-8")
    assert decisions.main([str(tmp_path)]) == 2
