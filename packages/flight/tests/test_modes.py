"""Tests of the table of modes. The proof compares every cell; this tests its main rules."""

from itertools import product

from pact.common.contracts.health import Mode
from pact.flight.motion.modes import Event, next_mode

ORDERS = {event for event in Event if event.startswith("order_")}


def test_only_an_order_leads_to_another_mode_than_safe() -> None:
    for mode, event in product(Mode, Event):
        after = next_mode(mode, event)
        if event not in ORDERS:
            assert after in {mode, Mode.SAFE}
        if after is None:
            assert event in ORDERS


def test_a_camera_fault_does_not_end_a_stow_but_ends_observing() -> None:
    assert next_mode(Mode.STOW, Event.NEW_OTHER_FAULT) is Mode.STOW
    assert next_mode(Mode.OBSERVING, Event.NEW_OTHER_FAULT) is Mode.SAFE
    assert next_mode(Mode.STOW, Event.NEW_GIMBAL_FAULT) is Mode.SAFE


def test_initialization_begins_only_in_safe_mode_and_ends_there() -> None:
    begun = {mode for mode in Mode if next_mode(mode, Event.ORDER_INITIALIZATION)}
    assert begun == {Mode.SAFE, Mode.INITIALIZATION}
    assert next_mode(Mode.SAFE, Event.ORDER_INITIALIZATION) is Mode.INITIALIZATION
    assert next_mode(Mode.INITIALIZATION, Event.CHECKS_OVER) is Mode.SAFE
    assert next_mode(Mode.STOW, Event.CHECKS_OVER) is Mode.STOW


def test_a_stow_begins_from_every_mode_but_initialization() -> None:
    for mode in Mode:
        wanted = None if mode is Mode.INITIALIZATION else Mode.STOW
        assert next_mode(mode, Event.ORDER_STOW) is wanted


def test_an_order_that_is_not_valid_is_refused_in_every_mode() -> None:
    assert {next_mode(mode, Event.ORDER_NOT_VALID) for mode in Mode} == {None}
