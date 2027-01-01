"""Unit tests for pact.common.settings_file."""

import json
import math
import re

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from pact.common.contracts.units import Radians, Seconds
from pact.common.settings_file import CardPurpose, CardValues, make_card, read_card

FINITE = st.floats(-1e9, 1e9)
NAMES = st.text(st.characters(categories=["L"]), min_size=1)
type Pair = tuple[Seconds, Radians]


def read_pair(file: CardValues) -> Pair:
    return file.number("gap", Seconds), file.number("a.b.angle", Radians)


def entry(value: object, unit: str = "s", status: str = "settled", **more: object) -> object:
    return {"value": value, "unit": unit, "status": status, **more}


def book(gap: object, angle: object = None) -> bytes:
    content = {"gap": gap, "a": {"b": {"angle": angle or entry(5, "deg")}}}
    return json.dumps(content).encode()


def card(**changes: object) -> bytes:
    made = json.loads(make_card(book(entry(15)), read_pair, CardPurpose.FLIGHT))
    return json.dumps(made | changes).encode()


@given(number=FINITE, count=st.integers(), word=st.text())
def test_every_value_arrives_as_it_is(number: float, count: int, word: str) -> None:
    file = CardValues({"number": number, "count": count, "word": word})
    assert file.number("number", Seconds) == number
    assert file.whole("count") == count
    assert file.text("word") == word
    assert re.fullmatch("[0-9a-f]{12}", file.finish())


@pytest.mark.parametrize("value", [True, "1", None, [1]])
def test_a_number_has_to_be_one(value: object) -> None:
    with pytest.raises(ValueError, match="`a` has to be a number, not"):
        CardValues({"a": value}).number("a", float)


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan, 10**400, -(10**400)])
def test_a_number_has_to_be_finite(value: float) -> None:
    with pytest.raises(ValueError, match="`a` has to be finite"):
        CardValues({"a": value}).number("a", float)


@pytest.mark.parametrize("value", [True, "1", 1.0, [1]])
def test_a_whole_number_has_to_be_one(value: object) -> None:
    with pytest.raises(ValueError, match="`a` has to be a whole number, not"):
        CardValues({"a": value}).whole("a")


@given(value=st.integers() | st.booleans() | FINITE)
def test_text_has_to_be_text(value: object) -> None:
    with pytest.raises(ValueError, match="`a` has to be text, not"):
        CardValues({"a": value}).text("a")


@given(name=NAMES)
def test_every_name_is_read_exactly_once(name: str) -> None:
    file = CardValues({f"t.{name}": 1})
    with pytest.raises(ValueError, match="there is no setting t"):
        file.finish()
    assert file.whole(f"t.{name}") == 1
    file.finish()
    with pytest.raises(ValueError, match="is missing"):
        file.whole(f"t.{name}")


def test_the_layout_tells_names_and_units_but_not_order_or_values() -> None:
    def layout(value: int, *names: str, unit: type = Seconds) -> str:
        file = CardValues(dict.fromkeys(names, value))
        for name in names:
            file.number(name, unit)
        return file.finish()

    assert layout(1, "a", "b") == layout(2, "b", "a")
    assert len({layout(1, "a"), layout(1, "b"), layout(1, "a", unit=Radians)}) == 3
    assert CardValues({}).finish() == "e3b0c44298fc"


@given(gap=FINITE, angle=FINITE)
@example(gap=0.0, angle=5e-324)
def test_a_card_holds_the_values_in_the_units_of_formulas(gap: float, angle: float) -> None:
    made = make_card(book(entry(gap), entry(angle, "deg")), read_pair, CardPurpose.FLIGHT)
    assert read_card(made, read_pair, allow_test=False) == (gap, math.radians(angle))
    rate = make_card(book(entry(gap), entry(angle, "deg/s")), read_pair, CardPurpose.FLIGHT)
    assert rate == made
    in_radians = json.loads(
        make_card(book(entry(gap), entry(angle, "rad")), read_pair, CardPurpose.FLIGHT)
    )
    assert in_radians["settings"].pop("a.b.angle") == angle
    in_degrees = json.loads(made)
    del in_degrees["settings"]["a.b.angle"]
    assert in_radians == in_degrees


def test_a_card_looks_like_this() -> None:
    made = make_card(book(entry(15, status="provisional")), read_pair, CardPurpose.TEST).decode()
    assert made.splitlines()[:2] == ["{", '  "purpose": "test",']
    assert made.splitlines()[3:] == [
        '  "not_settled": [',
        '    "gap"',
        "  ],",
        '  "settings": {',
        '    "a.b.angle": 0.08726646259971647,',
        '    "gap": 15',
        "  }",
        "}",
    ]
    assert made.endswith("}\n")


@given(status=st.sampled_from(["open", "provisional"]), value=FINITE)
def test_only_settled_values_may_fly(status: str, value: float) -> None:
    unsettled = book(entry(value, status=status))
    with pytest.raises(ValueError, match=r"^not settled: gap$"):
        make_card(unsettled, read_pair, CardPurpose.FLIGHT)
    made = make_card(unsettled, read_pair, CardPurpose.TEST)
    assert read_card(made, read_pair, allow_test=True)[0] == value
    with pytest.raises(ValueError, match=r"^this is not a flight card$"):
        read_card(made, read_pair, allow_test=False)


def test_all_unsettled_values_are_named() -> None:
    both = book(entry(1, status="open"), entry(1, "deg", "provisional"))
    with pytest.raises(ValueError, match=r"^not settled: a\.b\.angle, gap$"):
        make_card(both, read_pair, CardPurpose.FLIGHT)


def test_an_open_value_is_tested_with_its_stand_in() -> None:
    made = make_card(book(entry(None, status="open", bench_value=0)), read_pair, CardPurpose.TEST)
    assert read_card(made, read_pair, allow_test=True)[0] == 0
    empty = book(entry(None, status="open"), entry(None, "deg", "open"))
    with pytest.raises(ValueError, match=r"^nothing to test with: gap, a\.b\.angle$"):
        make_card(empty, read_pair, CardPurpose.TEST)


def test_a_test_card_may_hold_only_settled_values() -> None:
    made = make_card(book(entry(15)), read_pair, CardPurpose.TEST)
    assert read_card(made, read_pair, allow_test=True)[0] == 15


def test_a_flight_card_works_in_a_test_too() -> None:
    assert read_card(card(), read_pair, allow_test=True)[0] == 15


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        ({"purpose": "test"}, "this is not a flight card"),
        ({"purpose": ["flight"]}, "this is not a flight card"),
        ({"not_settled": ["gap"]}, "a flight card holds values that are not settled"),
        ({"not_settled": None}, "a flight card holds values that are not settled"),
        ({"note": 1}, "this is not a settings card"),
        ({"settings": [1]}, "this is not a settings card"),
        ({"layout": "0"}, "the card was made for software with other units"),
        ({"settings": {"gap": 1, "a.b.angle": 1, "c": 1}}, "there is no setting c"),
        ({"settings": {"gap": 1}}, "the setting `a.b.angle` is missing"),
    ],
)
def test_a_card_that_does_not_fit_is_refused(changes: dict[str, object], said: str) -> None:
    with pytest.raises(ValueError, match=f"^{re.escape(said)}$"):
        read_card(card(**changes), read_pair, allow_test=False)


@pytest.mark.parametrize(
    ("data", "said"),
    [
        (b"[]", "^it has to be one JSON object$"),
        (b'{"a": 1, "a": 1}', "^a name is there twice$"),
        (b"[" * 200_000, "^it is nested too deeply$"),
        (b"{}", "^this is not a settings card$"),
        (b"", "Expecting value"),
        (b"\xff", "decode"),
    ],
)
def test_a_damaged_card_is_refused(data: bytes, said: str) -> None:
    with pytest.raises(ValueError, match=said):
        read_card(data, read_pair, allow_test=True)


@given(size=st.integers(0, len(card()) - 1))
def test_a_card_that_was_cut_off_is_refused(size: int) -> None:
    with pytest.raises(ValueError, match=r"Expecting|Unterminated|delimiter"):
        read_card(card()[:size], read_pair, allow_test=True)
