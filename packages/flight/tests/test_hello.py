"""Unit tests for pact.flight.hello."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.flight import greet


def test_greet_default() -> None:
    assert greet() == "Hello, world!"


def test_greet_custom_name() -> None:
    assert greet("PACT") == "Hello, PACT!"


def test_greet_strips_whitespace() -> None:
    assert greet("  Alice  ") == "Hello, Alice!"


@given(st.text())
def test_greet_names_everyone_it_accepts(name: str) -> None:
    if name.strip():
        assert greet(name) == greet(f" {name} ") == f"Hello, {name.strip()}!"
    else:
        with pytest.raises(ValueError, match="blank"):
            greet(name)


def test_greet_rejects_blank() -> None:
    with pytest.raises(ValueError, match="blank"):
        greet("   ")
