import math

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from pact.common.contracts.units import Seconds
from pact.flight.motion.deadman_timer import contact_time_left

THREE_WEEKS = 1_814_400


@pytest.mark.parametrize(
    ("silence", "left"),
    [(0, 1_814_400), (86_400, 1_728_000), (1_814_399, 1), (1_814_400, 0), (1_814_401, 0)],
)
def test_the_time_runs_out_after_exactly_21_days(silence: int, left: int) -> None:
    assert contact_time_left(Seconds(500.0), Seconds(500.0 + silence)) == left


@given(st.integers(0, 10**8), st.integers(0, 10**8))
def test_the_time_left_and_the_silence_add_up_to_three_weeks(contact: int, silence: int) -> None:
    left = float(contact_time_left(Seconds(contact), Seconds(contact + silence)))
    assert left == max(0, THREE_WEEKS - silence)


@given(st.floats(), st.floats())
@example(math.inf, math.inf)
@example(-math.inf, 0.0)
@example(0.0, math.inf)
@example(1.0, 0.0)
@example(math.nan, 0.0)
def test_an_impossible_contact_is_an_error(contact: float, uptime: float) -> None:
    if math.isfinite(contact) and math.isfinite(uptime) and contact <= uptime:
        assert 0 <= float(contact_time_left(Seconds(contact), Seconds(uptime))) <= THREE_WEEKS
    else:
        with pytest.raises(ValueError, match="lie in the past"):
            contact_time_left(Seconds(contact), Seconds(uptime))
