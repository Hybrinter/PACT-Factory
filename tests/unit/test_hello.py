"""Unit tests for pact_factory.hello."""

import pytest

from pact_factory import greet


def test_greet_default() -> None:
    assert greet() == "Hello, world!"


def test_greet_custom_name() -> None:
    assert greet("PACT") == "Hello, PACT!"


def test_greet_strips_whitespace() -> None:
    assert greet("  Alice  ") == "Hello, Alice!"


def test_greet_rejects_blank() -> None:
    with pytest.raises(ValueError, match="blank"):
        greet("   ")
