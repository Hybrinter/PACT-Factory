"""Whatever the software asks, the gimbal's controller never hears of more than 5 degrees a second.

HAR-007. The numbers are written out here, so that changing the limit in the code fails this test.
"""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.common.contracts.devices import DeviceError
from pact.common.contracts.units import Radians, RadiansPerSecond
from pact.flight.drivers.xdc import Command, Controller

SPEED_LETTERS = ("SSPD", "ISPD")
STARTING_LETTERS = ("DPOS", str(Command.SEARCH))
FACTORY_SPEED = 10_000


class PretendedController:
    """Remembers its settings, and which speeds it had whenever a movement started."""

    def __init__(self, *, loses_speeds: bool = False) -> None:
        self.settings = dict.fromkeys(SPEED_LETTERS, FACTORY_SPEED) | {"STAT": 1 << 8}
        self.loses_speeds = loses_speeds
        self.speeds_heard: list[int] = []
        self.speeds_at_start: list[int] = []
        self.answers: list[bytes] = []

    def write(self, data: bytes, /) -> int:
        letters, _, value = data.decode().strip().partition("=")
        if value == "?":
            self.answers.append(f"{letters}={self.settings[letters]}\n".encode())
        elif letters in SPEED_LETTERS:
            self.speeds_heard.append(int(value))
            if not self.loses_speeds:
                self.settings[letters] = int(value)
        elif letters in STARTING_LETTERS:
            used = SPEED_LETTERS[STARTING_LETTERS.index(letters)]
            self.speeds_at_start.append(self.settings[used])
        return len(data)

    def readline(self) -> bytes:
        return self.answers.pop(0) if self.answers else b""

    def reset_input_buffer(self) -> None:
        self.answers.clear()


ANY_RATE = st.floats(min_value=0, exclude_min=True)


@given(ANY_RATE, st.integers(-64_800, 64_800))
def test_a_move_never_gets_more_than_5_degrees_per_second(rate: float, position: int) -> None:
    pretended = PretendedController()
    Controller(pretended).move_to(position, RadiansPerSecond(rate))
    assert pretended.speeds_heard == pretended.speeds_at_start
    assert 1 <= pretended.speeds_at_start[0] <= 500


@given(ANY_RATE, st.sampled_from([0, 1]))
def test_a_search_never_gets_more_than_5_degrees_per_second(rate: float, direction: int) -> None:
    pretended = PretendedController()
    Controller(pretended).search(direction, RadiansPerSecond(rate), Radians(0.01))
    assert pretended.speeds_heard == pretended.speeds_at_start
    assert 1 <= pretended.speeds_at_start[0] <= 500


@pytest.mark.parametrize("degrees_per_second", [0.01, 1.0, 4.99, 5.0])
def test_slower_speeds_are_not_changed(degrees_per_second: float) -> None:
    pretended = PretendedController()
    Controller(pretended).move_to(0, RadiansPerSecond(math.radians(degrees_per_second)))
    assert pretended.speeds_at_start == [round(degrees_per_second * 100)]


def test_nothing_starts_if_the_controller_did_not_take_its_speed() -> None:
    pretended = PretendedController(loses_speeds=True)
    controller = Controller(pretended)
    with pytest.raises(DeviceError):
        controller.move_to(0, RadiansPerSecond(0.01))
    with pytest.raises(DeviceError):
        controller.search(0, RadiansPerSecond(0.01), Radians(0.01))
    assert pretended.speeds_at_start == []
