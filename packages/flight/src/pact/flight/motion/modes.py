"""Deciding the mode, exactly as the owner's table says (SAF-020). Nothing else may do so."""

from enum import StrEnum

from pact.common.contracts.health import Mode

FIRST_MODE = Mode.SAFE


class Event(StrEnum):
    """All that can change the mode. The names are those of the rows in the table.

    `ORDER_NOT_VALID` stands for every order that lacks something it needs. The other orders are
    those that lack nothing.
    """

    START_OF_MOTION = "start_of_motion"
    CHECKS_OVER = "checks_over"
    DIAGNOSIS_OVER = "diagnosis_over"
    DANGER = "danger"
    NEW_GIMBAL_FAULT = "new_gimbal_fault"
    NEW_OTHER_FAULT = "new_other_fault"
    LISTED_FAULT = "listed_fault"
    ORDER_SAFE = "order_safe"
    ORDER_INITIALIZATION = "order_initialization"
    ORDER_STANDBY = "order_standby"
    ORDER_STOW = "order_stow"
    ORDER_OBSERVE = "order_observe"
    ORDER_DIAGNOSIS = "order_diagnosis"
    ORDER_NOT_VALID = "order_not_valid"


_ALL = frozenset(Mode)

_ENDS = {
    Event.START_OF_MOTION: _ALL,
    Event.CHECKS_OVER: frozenset({Mode.INITIALIZATION}),
    Event.DIAGNOSIS_OVER: frozenset({Mode.DIAGNOSIS}),
    Event.DANGER: _ALL,
    Event.NEW_GIMBAL_FAULT: _ALL - {Mode.INITIALIZATION},
    Event.NEW_OTHER_FAULT: _ALL - {Mode.INITIALIZATION, Mode.STOW},
    Event.LISTED_FAULT: frozenset({Mode.OBSERVING}),
    Event.ORDER_SAFE: _ALL,
}

_BEGINS = {
    Event.ORDER_INITIALIZATION: (Mode.INITIALIZATION, {Mode.SAFE, Mode.INITIALIZATION}),
    Event.ORDER_STANDBY: (Mode.STANDBY, {Mode.SAFE, Mode.STANDBY}),
    Event.ORDER_STOW: (Mode.STOW, _ALL - {Mode.INITIALIZATION}),
    Event.ORDER_OBSERVE: (Mode.OBSERVING, _ALL - {Mode.INITIALIZATION, Mode.DIAGNOSIS}),
    Event.ORDER_DIAGNOSIS: (Mode.DIAGNOSIS, {Mode.SAFE}),
}


def next_mode(mode: Mode, event: Event) -> Mode | None:
    """Look up what follows from an event.

    Args:
        mode: The present one.
        event: What has just happened.

    Returns:
        The mode from now on, often the same one; or nothing if the event is an order that has to
        be refused. Only an order ever leads to another mode than `SAFE`.
    """
    if event is Event.ORDER_NOT_VALID:
        return None
    if event in _ENDS:
        return Mode.SAFE if mode in _ENDS[event] else mode
    goal, sources = _BEGINS[event]
    return goal if mode in sources else None
