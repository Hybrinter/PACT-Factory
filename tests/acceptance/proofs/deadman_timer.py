"""The ground may stay silent for exactly 21 days (SAF-007)."""

import math

from pact.common.contracts.units import Seconds
from pact.flight.motion.deadman_timer import contact_time_left

NOTHING, THREE_WEEKS = Seconds(0.0), Seconds(1_814_400.0)


def is_possible(last_contact: Seconds, uptime: Seconds) -> bool:
    return -math.inf < float(last_contact) <= float(uptime) < math.inf


def prove_the_time_runs_out_after_exactly_21_days(last_contact: Seconds, uptime: Seconds) -> None:
    if not is_possible(last_contact, uptime):
        return
    silence = uptime - last_contact
    left = THREE_WEEKS - silence if silence < THREE_WEEKS else NOTHING
    assert contact_time_left(last_contact, uptime) == left


def prove_the_time_left_is_never_below_0_or_above_21_days(
    last_contact: Seconds, uptime: Seconds
) -> None:
    if is_possible(last_contact, uptime):
        assert NOTHING <= contact_time_left(last_contact, uptime) <= THREE_WEEKS


def prove_an_impossible_contact_is_an_error(last_contact: Seconds, uptime: Seconds) -> None:
    if is_possible(last_contact, uptime):
        return
    try:
        contact_time_left(last_contact, uptime)
    except ValueError:
        return
    raise AssertionError
