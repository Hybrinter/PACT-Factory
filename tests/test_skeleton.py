"""Tests that hold for every module of every package, written or not."""

import dataclasses
import importlib
import inspect
import pkgutil
from types import ModuleType

import pytest

from pact import bench, common, flight, ground, training


def modules() -> list[ModuleType]:
    return [
        importlib.import_module(found.name)
        for package in (bench, common, flight, ground, training)
        for found in pkgutil.walk_packages(package.__path__, f"{package.__name__}.")
    ]


def records() -> list[type]:
    return [
        found
        for module in modules()
        for _, found in inspect.getmembers(module, dataclasses.is_dataclass)
        if isinstance(found, type) and found.__module__ == module.__name__
    ]


def test_every_part_is_found() -> None:
    names = {module.__name__ for module in modules()}
    assert {
        "pact.bench.world.gimbal",
        "pact.common.vision.approval",
        "pact.flight.motion.loop",
        "pact.ground.session",
        "pact.training.judge",
    } <= names


@pytest.mark.parametrize("record", records())
def test_records_cannot_change_and_have_no_defaults(record: type) -> None:
    signature = inspect.signature(record)
    assert vars(record)["__dataclass_params__"].frozen
    for parameter in signature.parameters.values():
        assert parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert parameter.default is inspect.Parameter.empty
