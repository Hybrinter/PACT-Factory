"""Unit tests for pact.common.settings_file."""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.common.contracts.units import Radians, Seconds
from pact.common.settings_file import SettingsFile

FINITE = st.floats(-1e9, 1e9)
WORDS = st.text(min_size=1).filter(lambda word: word != "undecided" and word[:8] != "assumed ")


def bench(tables: dict[str, object]) -> SettingsFile:
    return SettingsFile(tables, allow_assumed=True)


@given(number=FINITE)
def test_a_number_gets_the_unit_in_its_name(number: float) -> None:
    file = bench({"t_s": number, "a": {"x_deg": number, "b": {"y_deg_per_s": number}}})
    assert file.number("t_s", Seconds) == number
    assert file.number("a.x_deg", Radians) == math.radians(number)
    assert file.number("a.b.y_deg_per_s", float) == math.radians(number)
    file.finish()


@given(number=FINITE, count=st.integers(), word=WORDS)
def test_a_guess_reads_like_a_choice_on_the_bench(number: float, count: int, word: str) -> None:
    chosen: dict[str, object] = {"number": number, "count": count, "word": word}
    assumed: dict[str, object] = {name: f"assumed {value}" for name, value in chosen.items()}
    for tables in (chosen, assumed):
        file = bench(tables)
        assert file.number("number", float) == number
        assert file.whole("count") == count
        assert file.text("word") == word
        file.finish()


@given(word=WORDS)
def test_only_chosen_values_may_fly(word: str) -> None:
    assert SettingsFile({"a": word}, allow_assumed=False).text("a") == word
    with pytest.raises(ValueError, match=r"value for a, t\.b$"):
        SettingsFile({"a": f"assumed {word}", "t": {"b": "undecided"}}, allow_assumed=False)


def test_an_undecided_value_is_refused_everywhere() -> None:
    with pytest.raises(ValueError, match=r"value for a$"):
        bench({"a": "undecided", "b": "assumed 1", "c": 1})


@pytest.mark.parametrize("value", [True, "1", "assumed x", "assumed nan", math.inf, math.nan, [1]])
def test_a_number_has_to_be_one(value: object) -> None:
    with pytest.raises(ValueError, match=r"number|finite|convert"):
        bench({"a": value}).number("a", float)


@pytest.mark.parametrize("value", [True, "1", "assumed 1.5", 1.0, [1]])
def test_a_whole_number_has_to_be_one(value: object) -> None:
    with pytest.raises(ValueError, match=r"whole|invalid"):
        bench({"a": value}).whole("a")


@given(value=st.integers() | st.booleans() | FINITE)
def test_text_has_to_be_text(value: object) -> None:
    with pytest.raises(ValueError, match="text"):
        bench({"a": value}).text("a")


@given(name=st.text(st.characters(categories=["L"]), min_size=1))
def test_every_name_is_read_exactly_once(name: str) -> None:
    file = bench({"t": {name: 1}})
    with pytest.raises(ValueError, match="there is no setting t"):
        file.finish()
    assert file.whole(f"t.{name}") == 1
    file.finish()
    with pytest.raises(ValueError, match="is missing"):
        file.whole(f"t.{name}")


def test_tables_in_too_many_tables_are_not_settings() -> None:
    deep: dict[str, object] = {"a": {"b": {"c": {"d": 1}}}}
    assert bench(deep).whole("a.b.c.d") == 1
    with pytest.raises(ValueError, match="is missing"):
        bench({"z": deep}).whole("z.a.b.c.d")
