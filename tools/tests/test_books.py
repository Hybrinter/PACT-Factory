"""A settings book must explain every setting, and nothing in it may contradict the code."""

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from codecheck import books, fixed_book

CODE = '''
class Inner:
    """What to look for.

    Attributes:
        gap: How long an image may show
            no plume.
        smallest: The fewest pixels.
        name: Of the model.
        angle: From straight down.
        room_bytes: Space to keep.
    """

    gap: Seconds
    smallest: int
    name: str
    angle: Radians
    room_bytes: int

    def check(self) -> None:
        local: Seconds = 1

class FlightSettings:
    """All.

    Attributes:
        inner: More.
        share: From 0 to 1.
    """

    inner: Inner
    share: Unitless
'''
type Fields = dict[str, object]


def setting(meaning: str, value: object, unit: str, **more: object) -> Fields:
    fields: Fields = {
        "meaning": meaning,
        "value": value,
        "unit": unit,
        "status": "provisional",
        "source": "simulated: docs/report.md",
        "reason": "not recorded",
        "revisit": "It is measured.",
    }
    return {name: found for name, found in (fields | more).items() if found is not None}


def book(**gap: object) -> dict[str, Fields]:
    return {
        "inner": {
            "gap": setting("How long an image may show no plume.", 15, "s") | gap,
            "smallest": setting("The fewest pixels.", 20, "px"),
            "name": setting("Of the model.", "first", "none"),
            "angle": setting("From straight down.", 5.5, "deg"),
            "room_bytes": setting("Space to keep.", 9, "byte"),
        },
        "share": setting("From 0 to 1.", 1, "none"),
    }


def build(root: Path, text: str) -> Path:
    path, _ = books.RECORDS["flight"]
    for name, content in {
        path: CODE,
        "docs/report.md": "",
        "docs/decisions/tracking.toml": "[TRK-006]\n",
        "tests/test_gap.py": "def test_gap(): ...\n",
        "config/books/flight_settings.json": text,
    }.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(content, encoding="utf-8")
    return root


def messages(root: Path, content: str | Mapping[str, object]) -> list[str]:
    text = content if isinstance(content, str) else books.layout(books.complete({**content}, {}))
    return [f"{found.rule} {found.message}" for found in books.check(build(root, text))]


def without(name: str, **more: object) -> dict[str, Fields]:
    content = book()
    gap = setting("How long an image may show no plume.", 15, "s") | more
    content["inner"]["gap"] = {key: value for key, value in gap.items() if key != name}
    return content


def test_a_complete_book_passes(tmp_path: Path) -> None:
    assert messages(tmp_path, book()) == []


@pytest.mark.parametrize(
    "gap",
    [
        {"decision": "TRK-006", "reason": "TRK-006 needs it."},
        {"source": "assumed"},
        {"source": "document: https://example.org/a/b"},
        {"source": "simulated: docs/report.md#table 3"},
        {"status": "settled"},
        {"status": "settled", "source": "assumed", "test": "tests/test_gap.py::test_gap"},
        {"value": 0.5},
    ],
)
def test_what_a_setting_may_say(tmp_path: Path, gap: Fields) -> None:
    assert messages(tmp_path, book(**gap)) == []


@pytest.mark.parametrize(
    ("gap", "said"),
    [
        ({"status": "assumed"}, "SHAPE inner.gap: `status` has to be one of open, provisional,"),
        ({"status": ["open"]}, "SHAPE inner.gap: `status` has to be one of"),
        ({"note": "x"}, "SHAPE inner.gap: a value that is provisional has no `note`"),
        ({"bench_value": 3}, "SHAPE inner.gap: a value that is provisional has no `bench_value`"),
        ({"reason": " "}, "SHAPE inner.gap: `reason` has to be text"),
        ({"reason": ["a"]}, "SHAPE inner.gap: `reason` has to be text"),
        ({"reason": "x" * 241}, "LONG inner.gap: `reason` has 241 characters; 240 are allowed"),
        ({"source": "owner: " + "x" * 114}, "LONG inner.gap: `source` has 121 characters"),
        ({"value": "15"}, "VALUE inner.gap: `value` has to be of the type `Seconds`"),
        ({"value": True}, "VALUE inner.gap: `value` has to be of the type `Seconds`"),
        ({"value": None}, "VALUE inner.gap: `value` has to be of the type `Seconds`"),
        ({"unit": "ms"}, "VALUE inner.gap: `unit` has to be `s`"),
        ({"source": "docs/report.md"}, "SOURCE inner.gap: `source` has to start with one of"),
        ({"source": "measured:"}, "SOURCE inner.gap: `source` has to say where it was measured"),
        ({"source": "document: docs/no.md"}, "SOURCE inner.gap: there is no file `docs/no.md`"),
        ({"test": "tests/test_gap.py::test_x"}, "SOURCE inner.gap: there is no test"),
        ({"decision": "TRK-007"}, "SOURCE inner.gap: there is no decision TRK-007"),
        ({"reason": "As in TRK-007."}, "SOURCE inner.gap: there is no decision TRK-007"),
        ({"status": "settled", "source": "assumed"}, "SOURCE inner.gap: a guess is settled only"),
        ({"meaning": "Something else."}, "RECORD inner.gap: run `uv run tools/fix.py` to copy"),
    ],
)
def test_what_a_setting_may_not_say(tmp_path: Path, gap: Fields, said: str) -> None:
    found = messages(tmp_path, book(**gap))
    assert len(found) == 1
    assert found[0].startswith(said)


@pytest.mark.parametrize(
    ("status", "source", "problems"),
    [
        ("settled", "measured: docs/report.md#table 2", 0),
        ("settled", "measured: on the bench", 1),
        ("settled", "measured: https://example.org/a", 1),
        ("settled", "owner: it is fine", 1),
        ("settled", "simulated: docs/report.md", 1),
        ("provisional", "owner: it is fine", 0),
    ],
)
def test_some_values_need_a_measurement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: str, source: str, problems: int
) -> None:
    content = book(status=status, source=source)
    assert messages(tmp_path, content) == []
    monkeypatch.setattr(books, "TO_MEASURE", ("flight.inner.gap",))
    said = [found for found in messages(tmp_path, content) if "only a measurement" in found]
    assert len(said) == problems


def test_every_value_that_needs_a_measurement_exists() -> None:
    root = Path(__file__).resolve().parents[2]
    names = {f"{name}.{setting}" for name in books.RECORDS for setting in books.in_code(root, name)}
    assert set(books.TO_MEASURE) <= names


FACTS = """
[drive]
status = "provisional"
[drive.size]
value = 15
unit = "s"
status = "settled"
[drive.limit]
value = 15
unit = "s"
[drive.speed]
status = "open"
"""


@pytest.mark.parametrize(
    ("gap", "said"),
    [
        ({"source": "document: hardware/payload.toml#drive.size"}, []),
        ({"source": "document: hardware/payload.toml#drive.limit"}, []),
        ({"source": "document: hardware/facility.toml#drive.size"}, []),
        ({"value": 16}, ["`hardware/payload.toml` says 15 s for `drive.size`"]),
        ({"value": 15.0}, ["`hardware/payload.toml` says 15 s for `drive.size`"]),
        ({"status": "settled"}, ["this cannot be more certain than `drive.size` of"]),
        ({"source": "document: hardware/payload.toml#drive.speed"}, ["has no single value"]),
        ({"source": "document: hardware/payload.toml#drive.mass"}, ["has no fact `drive.mass`"]),
        ({"source": "document: hardware/payload.toml#drive"}, ["has no fact `drive`"]),
        ({"source": "document: hardware/payload.toml"}, ["has no fact ``"]),
        ({"source": "document: hardware/carrier.toml#a.b"}, ["`hardware/carrier.toml` cannot be"]),
        ({"source": "document: hardware/x.toml#a.b"}, ["there is no record `hardware/x.toml`"]),
    ],
)
def test_a_setting_agrees_with_the_hardware(tmp_path: Path, gap: Fields, said: list[str]) -> None:
    (tmp_path / "hardware").mkdir()
    for name, text in {"payload": FACTS, "carrier": "[", "facility": FACTS, "x": ""}.items():
        (tmp_path / f"hardware/{name}.toml").write_text(text, encoding="utf-8")
    source = {"source": "document: hardware/payload.toml#drive.size"}
    found = messages(tmp_path, book(**source | gap))
    assert len(found) == len(said)
    assert all(text in one for text, one in zip(said, found, strict=True))


@pytest.mark.parametrize("name", ["unit", "source", "reason", "revisit"])
def test_no_field_may_be_left_out(tmp_path: Path, name: str) -> None:
    said = f"SHAPE inner.gap: a value that is provisional needs `{name}`"
    assert said in messages(tmp_path, without(name))


def test_an_open_value_is_null_and_may_have_a_stand_in(tmp_path: Path) -> None:
    fields = {"status": "open", "value": None, "bench_value": 15}
    assert messages(tmp_path, without("source", **fields)) == []
    assert messages(tmp_path, without("source", **fields | {"value": 15})) == [
        "SHAPE inner.gap: a value that is open is null; a number for tests goes in `bench_value`"
    ]
    assert messages(tmp_path, without("source", **fields | {"bench_value": "x"})) == [
        "VALUE inner.gap: `bench_value` has to be of the type `Seconds`"
    ]


def test_the_book_has_the_settings_of_the_record(tmp_path: Path) -> None:
    content: Fields = {**book(), "extra": setting("Not in the code.", 1, "none")}
    del content["share"]
    assert messages(tmp_path, content) == [
        "RECORD share: this setting is missing",
        "RECORD extra: the code has no such setting",
    ]
    assert messages(tmp_path, {**book(), "share": 1}) == [
        "SHAPE share: a setting has fields, such as `value` and `unit`"
    ]


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("[]", "the file has to hold one object"),
        ("{", "cannot be read"),
        ('{"a": 1, "a": 2}', "`a` is there twice"),
        ('{"inner.gap": 1}', "`inner.gap` has to be a name as in Python, without dots"),
        ('{"a": NaN}', "NaN is not a number in JSON"),
        ('{"a": 1} // why', "cannot be read"),
        (json.dumps(book()), "run `uv run tools/fix.py` to lay it out"),
    ],
)
def test_a_file_that_misleads_is_refused(tmp_path: Path, text: str, said: str) -> None:
    found = messages(tmp_path, text)
    assert len(found) == 1
    assert said in found[0]


@pytest.mark.parametrize("value", ["1e999", "-1e999"])
def test_a_number_is_finite(tmp_path: Path, value: str) -> None:
    text = books.layout(book()).replace('"value": 15,', f'"value": {value},')
    assert "VALUE inner.gap: `value` has to be of the type `Seconds`" in messages(tmp_path, text)


@pytest.mark.parametrize(
    ("name", "kind", "expected"),
    [
        ("flight.tracking.entry_angle", "Radians", ("deg",)),
        ("flight.tracking.max_confirmation_angle", "Radians", ("rad",)),
        ("flight.pointing.correction", "RadiansPerSecond", ("rad/s",)),
        ("flight.pointing.lqr_error_duration", "Seconds", ("s",)),
        ("flight.storage.reserved_drive_bytes", "int", ("byte",)),
        ("flight.x", "Kelvin", ()),
    ],
)
def test_each_setting_has_one_unit(name: str, kind: str, expected: tuple[str, ...]) -> None:
    assert books.units(name, kind) == expected


def test_a_type_without_a_unit_is_reported(tmp_path: Path) -> None:
    root = build(tmp_path, books.layout(book()))
    path = root / books.RECORDS["flight"][0]
    path.write_text(CODE.replace("gap: Seconds", "gap: Kelvin"), encoding="utf-8")
    assert [found.message for found in books.check(root)] == [
        "inner.gap: this check knows no unit for the type `Kelvin`"
    ]


def test_a_finding_names_the_line_of_its_setting(tmp_path: Path) -> None:
    text = books.layout(book(unit="ms"))
    found = books.check(build(tmp_path, text))
    assert [text.splitlines()[one.line - 1].strip() for one in found] == ['"gap": {']


def test_fixing_copies_the_meaning_and_lays_out(tmp_path: Path) -> None:
    content = book(meaning="Old.")
    content["share"] = dict(reversed(content["share"].items()))
    del content["share"]["meaning"]
    root = build(tmp_path, json.dumps(content))
    assert books.main(["--write", str(root)]) == 0
    assert (root / "config/books/flight_settings.json").read_text(encoding="utf-8") == books.layout(
        book()
    )
    assert books.check(root) == []


def test_fixing_leaves_alone_what_it_cannot_read(tmp_path: Path) -> None:
    root = build(tmp_path, '{"a": 1, "a": 2}')
    assert books.main(["--write", str(root)]) == 0
    assert (root / "config/books/flight_settings.json").read_text(
        encoding="utf-8"
    ) == '{"a": 1, "a": 2}'


def test_only_books_belong_in_the_folder(tmp_path: Path) -> None:
    root = build(tmp_path, books.layout(book()))
    for path in ("config/books/notes.md", "config/old.json", "config/books/fixed.json"):
        (root / path).touch()
    assert [found.path for found in books.check(root)] == [
        "config/books/fixed.json",
        "config/books/notes.md",
        "config/old.json",
    ]
    (root / "config/cards").mkdir()
    assert "config/cards" not in [found.path for found in books.check(root)]


def test_the_exit_code_tells_missing_books_from_problems(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert books.main([str(tmp_path)]) == 0
    root = build(tmp_path, books.layout(book()))
    assert books.main([str(root)]) == 2
    monkeypatch.setattr(books, "RECORDS", {"flight": books.RECORDS["flight"]})
    assert books.main([str(root)]) == 0
    assert messages(root, book(unit="ms")) != []
    assert books.main([str(root)]) == 1


KINDS = """
[gimbal]
rate = "RadiansPerSecond"
factor = "Unitless"
lowest = "Radians"
[times]
limit = "Seconds"
"""
MODULE = f"""{fixed_book.HEAD}

import math
from typing import Final

from pact.common.contracts.units import RadiansPerSecond, Seconds

RATE: Final = RadiansPerSecond(math.radians(0.01))
FACTOR: Final = 4
LIMIT: Final = Seconds(120)
"""


def fixed() -> dict[str, Fields]:
    lowest = setting("The smallest angle.", None, "deg", status="open")
    del lowest["source"]
    lowest["value"] = None
    return {
        "gimbal": {
            "rate": setting("How fast.", 0.01, "deg/s"),
            "factor": setting("How often.", 4, "none"),
            "lowest": lowest,
        },
        "times": {"limit": setting("How long.", 120, "s")},
    }


def build_fixed(root: Path, content: Mapping[str, object], kinds: str = KINDS) -> Path:
    build(root, books.layout(book()))
    for name, text in {
        fixed_book.REQUIRED: kinds,
        fixed_book.BOOK: books.layout(books.complete({**content}, {})),
        fixed_book.MODULE: "",
    }.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")
    return root


def test_the_module_is_what_the_fixed_book_gives(tmp_path: Path) -> None:
    root = build_fixed(tmp_path, fixed())
    (said,) = books.check(root)
    assert said.path == fixed_book.MODULE
    assert "run `uv run tools/fix.py` to make it" in said.message
    assert books.main(["--write", str(root)]) == 0
    assert (root / fixed_book.MODULE).read_text(encoding="utf-8") == MODULE
    assert books.check(root) == []
    (root / fixed_book.MODULE).write_text(MODULE.replace("120", "121"), encoding="utf-8")
    assert [one.path for one in books.check(root)] == [fixed_book.MODULE]


def test_a_module_imports_only_what_it_needs() -> None:
    made = fixed_book.module({"as_built.drive_bytes": 9}, {"as_built.drive_bytes": "int"})
    assert "from typing import Final\n\nDRIVE_BYTES: Final = 9\n" in made
    assert "math" not in made
    assert "units" not in made


@pytest.mark.parametrize(
    ("group", "name", "changed", "said"),
    [
        ("gimbal", "rate", None, "RECORD gimbal.rate: this setting is missing"),
        ("gimbal", "lowest", None, "RECORD gimbal.lowest: this setting is missing"),
        (
            "gimbal",
            "more",
            setting("x", 1, "s"),
            "RECORD gimbal.more: tools/flight/fixed_values_schema.toml has",
        ),
        ("gimbal", "rate", setting("x", 1, "rad/s"), "VALUE gimbal.rate: `unit` has to be `deg/s`"),
        ("gimbal", "rate", setting("", 1, "deg/s"), "SHAPE gimbal.rate: `meaning` has to be text"),
        ("times", "limit", setting("x", 1, "s", decision="TRK-9"), "SOURCE times.limit: there is"),
        ("times", "limit", 1, "RECORD times: tools/flight/fixed_values_schema.toml has no such"),
    ],
)
def test_the_fixed_book_is_checked_like_every_book(
    tmp_path: Path, group: str, name: str, changed: object, said: str
) -> None:
    content = fixed()
    content[group][name] = changed
    if changed is None:
        del content[group][name]
    root = build_fixed(tmp_path, content)
    found = [f"{one.rule} {one.message}" for one in books.check(root)]
    assert any(one.startswith(said) for one in found)
    assert books.main(["--write", str(root)]) == 0
    assert (root / fixed_book.MODULE).read_text(encoding="utf-8") == ""


def test_a_fixed_value_has_a_name_of_its_own(tmp_path: Path) -> None:
    kinds = KINDS + 'rate = "Seconds"\ngap = "Seconds"\n'
    content = fixed()
    content["times"] |= {"rate": setting("x", 1, "s"), "gap": setting("x", 1, "s")}
    root = build_fixed(tmp_path, content, kinds)
    assert [one.message for one in books.check(root)] == [
        "gimbal.rate: another group has this name too",
        "times.rate: another group has this name too",
        "times.gap: a settings card has this name too, so give one of them another",
    ]


def test_the_module_needs_its_book(tmp_path: Path) -> None:
    root = build_fixed(tmp_path, fixed())
    (root / fixed_book.BOOK).unlink()
    assert books.main(["--write", str(root)]) == 0
    assert [one.message for one in books.check(root)] == [
        "the book of these values, config/books/fixed_values.json, is missing"
    ]


def test_every_fixed_value_has_a_known_type_and_no_name_twice() -> None:
    kinds = fixed_book.required(Path(__file__).resolve().parents[2])
    assert all(books.units(name, kind) for name, kind in kinds.items())
    assert len({fixed_book.constant(name) for name in kinds}) == len(kinds)


def test_the_records_of_this_repository_can_be_read() -> None:
    root = Path(__file__).resolve().parents[2]
    names = books.in_code(root, "flight")
    assert "tracking.exit_angle" in names
    assert [name for name, said in names.items() if not said.meaning] == []
