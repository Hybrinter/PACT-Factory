"""Tests that hold for every module of pact.flight, written or not."""

import dataclasses
import importlib
import inspect
import pkgutil
from types import ModuleType

import pytest

from pact import flight


def modules() -> list[ModuleType]:
    found = pkgutil.walk_packages(flight.__path__, "pact.flight.")
    return [importlib.import_module(one.name) for one in found]


def records() -> list[type]:
    return [
        found
        for module in modules()
        for _, found in inspect.getmembers(module, dataclasses.is_dataclass)
        if isinstance(found, type) and found.__module__ == module.__name__
    ]


def test_every_part_is_found() -> None:
    names = {module.__name__ for module in modules()}
    assert {"pact.flight.drivers.program", "pact.flight.motion.loop"} <= names


@pytest.mark.parametrize("record", records())
def test_records_cannot_change_and_have_no_defaults(record: type) -> None:
    signature = inspect.signature(record)
    assert vars(record)["__dataclass_params__"].frozen
    for parameter in signature.parameters.values():
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is inspect.Parameter.empty
