"""Tests of the XD-C controller. Several guard against faults of Xeryon's own Python library."""

import math
from collections.abc import Callable
from typing import override

import pytest
import serial
from hypothesis import given
from hypothesis import strategies as st

from pact.common.contracts.devices import DeviceError
from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds
from pact.flight.drivers import xdc
from pact.flight.drivers.xdc import FAULTS, Command, Controller, Status

KNOWN = int(Status.REFERENCE_KNOWN)
ONE_DEGREE = Radians(math.radians(1))
ONE_DEGREE_PER_SECOND = RadiansPerSecond(math.radians(1))


class Port:
    """A serial port with a pretended controller at its other end."""

    def __init__(self, status: int = 0, position: int = 0) -> None:
        self.answers = {"STAT": f"STAT={status}\n", "EPOS": f"EPOS={position}\n"}
        self.unread = b""
        self.lines: list[str] = []

    def write(self, data: bytes, /) -> int:
        line = data.decode()
        assert line.endswith("\n")
        self.lines.append(line.strip())
        tag, _, value = line.strip().partition("=")
        if value == "?":
            self.unread += self.answers[tag].encode("latin-1")
        elif tag in xdc.SPEEDS:
            self.answers[tag] = f"{line.strip()}\n"
        return len(data)

    def readline(self) -> bytes:
        line, end, self.unread = self.unread.partition(b"\n")
        return line + end

    def reset_input_buffer(self) -> None:
        self.unread = b""

    def orders(self) -> list[str]:
        return [line for line in self.lines if not line.endswith("?")]


class DeafPort(Port):
    """Its controller answers, but keeps the speeds it had."""

    def __init__(self, kept: int) -> None:
        super().__init__(status=KNOWN)
        self.kept = kept

    @override
    def write(self, data: bytes, /) -> int:
        taken = super().write(data)
        self.answers |= {speed: f"{speed}={self.kept}\n" for speed in xdc.SPEEDS}
        return taken


class BrokenPort(Port):
    @override
    def write(self, data: bytes, /) -> int:
        raise serial.SerialTimeoutException(f"cannot take {data!r}")


def start_move(controller: Controller) -> None:
    controller.move_to(0, ONE_DEGREE_PER_SECOND)


def start_search(controller: Controller) -> None:
    controller.search(0, ONE_DEGREE_PER_SECOND, ONE_DEGREE)


def test_nothing_is_sent_before_it_is_asked_for() -> None:
    port = Port()
    Controller(port)
    assert port.lines == []


def test_the_letters_that_start_a_search() -> None:
    assert list(Command.SEARCH) == ["I", "N", "D", "X"]


@pytest.mark.parametrize("command", list(Command))
def test_every_command_has_four_letters(command: Command) -> None:
    assert len(command) == 4


def test_configuring_neither_resets_nor_enables_nor_moves() -> None:
    port = Port()
    Controller(port).configure(Seconds(119.9))
    assert port.lines == ["INFO=0", "TOU2=119"]


@pytest.mark.parametrize("seconds", [-1.0, 0.0, 0.99, 65_536.0])
def test_the_motor_always_has_a_time_limit(seconds: float) -> None:
    port = Port()
    with pytest.raises(ValueError, match="time limit"):
        Controller(port).configure(Seconds(seconds))
    assert port.lines == []


@pytest.mark.parametrize("seconds", [1, 65_535])
def test_the_shortest_and_longest_time_limits_are_accepted(seconds: int) -> None:
    port = Port()
    Controller(port).configure(Seconds(seconds))
    assert port.lines[-1] == f"TOU2={seconds}"


def test_there_is_no_position_before_the_mark_has_passed() -> None:
    assert Controller(Port(status=0, position=1234)).position() is None


def test_position_after_the_mark_has_passed() -> None:
    port = Port(status=KNOWN, position=-1234)
    assert Controller(port).position() == -1234
    assert port.lines == ["STAT=?", "EPOS=?"]


def test_an_answer_that_was_cut_off_is_refused() -> None:
    port = Port(status=KNOWN)
    port.answers["EPOS"] = "EPOS=12"
    with pytest.raises(DeviceError, match="no whole answer"):
        Controller(port).position()


def test_a_silent_controller_is_an_error() -> None:
    port = Port()
    port.answers["STAT"] = ""
    with pytest.raises(DeviceError, match="no whole answer"):
        Controller(port).status()


def test_other_lines_are_passed_over() -> None:
    port = Port()
    port.answers["STAT"] = "345\n\u00ff\nEPOS=7\nSTAT = 1024\nSTAT=0\n"
    assert Controller(port).status() is Status.POSITION_REACHED


def test_a_controller_that_never_answers_is_not_awaited_forever() -> None:
    port = Port()
    port.answers["STAT"] = "EPOS=7\n" * (xdc.MOST_LINES + 1)
    with pytest.raises(DeviceError, match="did not answer"):
        Controller(port).status()


def test_an_answer_that_arrived_earlier_is_not_used() -> None:
    port = Port(status=KNOWN)
    port.unread = b"STAT=0\n"
    assert Status.REFERENCE_KNOWN in Controller(port).status()


def test_an_answer_that_is_no_number_is_an_error() -> None:
    port = Port()
    port.answers["STAT"] = "STAT=1x\n"
    with pytest.raises(DeviceError, match="cannot read STAT"):
        Controller(port).status()


def test_a_search_sets_its_limits_before_it_starts() -> None:
    port = Port()
    Controller(port).search(1, ONE_DEGREE_PER_SECOND, ONE_DEGREE)
    assert port.orders() == ["ILIM=360", "ISPD=100", f"{Command.SEARCH}=1"]


@pytest.mark.parametrize(
    ("direction", "rate", "error"),
    [(2, 1.0, 1.0), (-1, 1.0, 1.0), (0, 1.0, 0.0), (0, 0.0, 1.0)],
)
def test_a_search_that_makes_no_sense_is_refused(direction: int, rate: float, error: float) -> None:
    port = Port()
    with pytest.raises(ValueError, match=r"cannot search|positive"):
        Controller(port).search(direction, RadiansPerSecond(rate), Radians(error))
    assert port.lines == []


def test_a_move_sets_its_speed_first() -> None:
    port = Port(status=KNOWN)
    Controller(port).move_to(-32_400, ONE_DEGREE_PER_SECOND)
    assert port.orders() == ["SSPD=100", "DPOS=-32400"]


def test_the_speed_is_confirmed_before_the_target_is_sent() -> None:
    port = Port(status=KNOWN)
    Controller(port).move_to(0, ONE_DEGREE_PER_SECOND)
    assert port.lines == ["STAT=?", "SSPD=100", "SSPD=?", "DPOS=0"]


@pytest.mark.parametrize("kept", [99, 101, 10_000])
@pytest.mark.parametrize("start", [start_move, start_search])
def test_nothing_starts_at_another_speed(kept: int, start: Callable[[Controller], None]) -> None:
    port = DeafPort(kept)
    with pytest.raises(DeviceError, match=f"PD at {kept}"):
        start(Controller(port))
    assert not {"DPOS", Command.SEARCH} & {line.partition("=")[0] for line in port.lines}


@pytest.mark.parametrize(
    ("value", "limited"), [(-5, 1), (0, 1), (1, 1), (499, 499), (500, 500), (501, 500)]
)
@pytest.mark.parametrize("command", xdc.SPEEDS)
def test_speeds_are_limited_as_they_are_sent(command: Command, value: int, limited: int) -> None:
    port = Port()
    Controller(port)._send(command, value)
    assert port.lines == [f"{command}={limited}"]


@given(st.sampled_from(Command), st.integers(-1_000_000, 1_000_000))
def test_only_speeds_are_limited(command: Command, value: int) -> None:
    limited = xdc.limit_value(command, value)
    assert limited == (min(max(value, 1), 500) if command in xdc.SPEEDS else value)


def test_a_move_needs_the_reference() -> None:
    port = Port()
    with pytest.raises(DeviceError, match="reference mark"):
        Controller(port).move_to(0, ONE_DEGREE_PER_SECOND)
    assert port.orders() == []


@pytest.mark.parametrize("position", [64_800, -64_800])
def test_half_a_turn_is_the_farthest_target(position: int) -> None:
    port = Port(status=KNOWN)
    Controller(port).move_to(position, ONE_DEGREE_PER_SECOND)
    assert port.orders()[-1] == f"DPOS={position}"


@pytest.mark.parametrize("position", [64_801, -64_801])
def test_a_target_beyond_half_a_turn_is_refused(position: int) -> None:
    port = Port(status=KNOWN)
    with pytest.raises(ValueError, match="half a turn"):
        Controller(port).move_to(position, ONE_DEGREE_PER_SECOND)
    assert port.lines == []


@pytest.mark.parametrize("fault", list(FAULTS))
@pytest.mark.parametrize("start", [start_move, start_search])
def test_nothing_moves_while_there_is_a_fault(
    fault: Status, start: Callable[[Controller], None]
) -> None:
    port = Port(status=KNOWN | fault)
    with pytest.raises(DeviceError, match=str(fault.name)):
        start(Controller(port))
    assert port.orders() == []


def test_faults_are_the_bits_that_the_manual_gives() -> None:
    assert int(FAULTS) == sum(1 << bit for bit in (2, 3, 12, 16, 18, 21))


def test_a_stop_has_been_sent_when_it_returns() -> None:
    port = Port()
    Controller(port).stop()
    assert port.lines == ["STOP=0"]


def test_enabling_the_motor_first_drops_the_old_target() -> None:
    port = Port()
    Controller(port).enable()
    assert port.lines == ["STOP=0", "ENBL=1"]


def test_a_failing_connection_is_an_error() -> None:
    with pytest.raises(DeviceError, match="cannot send STOP=0"):
        Controller(BrokenPort()).stop()


def test_a_line_too_long_for_the_controller_is_refused() -> None:
    port = Port()
    Controller(port)._send(Command.REVERSAL_ERROR, 12_345_678_901)
    with pytest.raises(ValueError, match="as long as"):
        Controller(port)._send(Command.REVERSAL_ERROR, 123_456_789_012)
    assert port.lines == ["ILIM=12345678901"]


@pytest.mark.parametrize(
    ("degrees_per_second", "steps"),
    [(0.001, 1), (0.01, 1), (0.5, 50), (0.99, 99), (1.09, 109), (4.99, 499)],
)
def test_slow_speeds_are_not_cut_to_whole_degrees(degrees_per_second: float, steps: int) -> None:
    assert xdc.to_speed_steps(RadiansPerSecond(math.radians(degrees_per_second))) == steps


@pytest.mark.parametrize("rate", [0.0, -1.0, math.nan])
def test_a_speed_has_to_be_positive(rate: float) -> None:
    with pytest.raises(ValueError, match="positive"):
        xdc.to_speed_steps(RadiansPerSecond(rate))


@pytest.mark.parametrize("degrees_per_second", [5, 5.01, 360, 1e300, math.inf])
def test_a_speed_above_the_highest_becomes_the_highest(degrees_per_second: float) -> None:
    rate = RadiansPerSecond(math.radians(degrees_per_second))
    assert xdc.to_speed_steps(rate) == xdc.HIGHEST_SPEED_STEPS == 500


def test_one_turn_of_the_49_version() -> None:
    assert xdc.to_counts(Radians(math.tau)) == 129_600
    assert float(xdc.to_radians(1)) * 1e6 == pytest.approx(48.48, abs=0.01)


@given(st.integers(-1_000_000, 1_000_000))
def test_counts_survive_the_way_to_radians_and_back(counts: int) -> None:
    assert xdc.to_counts(xdc.to_radians(counts)) == counts


def test_the_port_is_opened_for_this_program_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def pretend(*given: object, **named: object) -> None:
        calls.append((given, named))

    monkeypatch.setattr(serial, "Serial", pretend)
    xdc.open_connection("/dev/gimbal", Seconds(0.2))
    named = {"timeout": 0.2, "write_timeout": 0.2, "exclusive": True}
    assert calls == [(("/dev/gimbal", 115_200), named)]


def test_a_missing_port_is_an_error() -> None:
    with pytest.raises(DeviceError, match="cannot open"):
        xdc.open_connection("/dev/there-is-no-such-port", Seconds(0.1))


DEGREES_PER_SECOND = st.floats(0.01, 5)


@given(DEGREES_PER_SECOND)
def test_the_speed_sent_is_within_half_a_step(degrees_per_second: float) -> None:
    steps = xdc.to_speed_steps(RadiansPerSecond(math.radians(degrees_per_second)))
    assert steps / 100 == pytest.approx(degrees_per_second, abs=0.00501)


@given(st.floats(1, 65_535))
def test_the_motor_never_stays_on_longer_than_asked(seconds: float) -> None:
    port = Port()
    Controller(port).configure(Seconds(seconds))
    assert seconds - 1 < int(port.lines[-1].removeprefix("TOU2=")) <= seconds


@given(st.integers(0, 2**24 - 1), st.integers(-99_999_999, 99_999_999))
def test_a_position_is_given_only_with_a_reference(status: int, position: int) -> None:
    controller = Controller(Port(status, position))
    assert int(controller.status()) == status
    assert controller.position() == (position if status & 1 << 8 else None)


@given(st.integers(0, 2**24 - 1), st.integers(-64_800, 64_800), DEGREES_PER_SECOND)
def test_a_move_starts_only_with_a_reference_and_no_fault(
    status: int, position: int, degrees_per_second: float
) -> None:
    port = Port(status)
    rate = RadiansPerSecond(math.radians(degrees_per_second))
    if status & KNOWN and not status & int(FAULTS):
        Controller(port).move_to(position, rate)
        speed = xdc.to_speed_steps(rate)
        assert port.orders() == [f"SSPD={speed}", f"DPOS={position}"]
    else:
        with pytest.raises(DeviceError):
            Controller(port).move_to(position, rate)
        assert port.orders() == []


@given(st.sampled_from([0, 1]), DEGREES_PER_SECOND, st.integers(1, 10_000))
def test_a_search_sends_what_it_was_given(
    direction: int, degrees_per_second: float, counts: int
) -> None:
    port = Port()
    rate = RadiansPerSecond(math.radians(degrees_per_second))
    Controller(port).search(direction, rate, xdc.to_radians(counts))
    speed = xdc.to_speed_steps(rate)
    assert port.orders() == [f"ILIM={counts}", f"ISPD={speed}", f"{Command.SEARCH}={direction}"]


@given(st.integers(0, 2**24 - 1))
def test_stopping_and_enabling_work_in_any_state(status: int) -> None:
    port = Port(status)
    Controller(port).stop()
    Controller(port).enable()
    assert port.lines == ["STOP=0", "STOP=0", "ENBL=1"]


def configure(controller: Controller) -> None:
    controller.configure(Seconds(1))


@pytest.mark.parametrize("order", [configure, Controller.enable, Controller.status])
def test_every_order_reports_a_failing_connection(order: Callable[[Controller], object]) -> None:
    with pytest.raises(DeviceError):
        order(Controller(BrokenPort()))


@given(st.text("abcdefghijklmnopqrstuvwxyz", min_size=1, max_size=20))
def test_no_port_that_is_missing_can_be_opened(name: str) -> None:
    with pytest.raises(DeviceError, match=name):
        xdc.open_connection(f"/no-such-directory/{name}", Seconds(0.1))
