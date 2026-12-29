"""The real loop of `motion` against the simulated gimbal. All limits are invented."""

import math
from dataclasses import replace
from typing import override

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from pact.bench.world.clock import SimulatedClock
from pact.bench.world.gimbal import Mechanics, SimulatedGimbal
from pact.common.contracts.commands import (
    CommandReply,
    Diagnose,
    EnterSafeMode,
    EnterStandby,
    FindReference,
    Initialize,
    Knowledge,
    ModeCommand,
    Observe,
    Outcome,
    SlowMove,
    Stow,
    TakeRawImages,
)
from pact.common.contracts.devices import DeviceError
from pact.common.contracts.health import Danger, FaultKind, GimbalFault, Mode, OtherFault, Process
from pact.common.contracts.messages import (
    FaultNotice,
    GroundContact,
    LastAngle,
    ModeRequest,
    MotionReport,
    ObserverReady,
    TaskFinished,
)
from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds
from pact.flight.motion.limits import Limits
from pact.flight.motion.loop import MotionDevices, MotionInput, MotionLoop
from pact.flight.motion.watch import FaultLimits

STEP = Seconds(0.05)
LONG_STEP = Seconds(0.5)
DIGEST = "a digest"
THREE_WEEKS = Seconds(21 * 86_400.0)


def radians(degrees: float) -> Radians:
    return Radians(math.radians(degrees))


MECHANICS = Mechanics(
    nadir_stop=radians(0),
    ram_stop=radians(90),
    reference=radians(87),
    highest_rate=RadiansPerSecond(math.radians(5)),
    encoder_step=radians(360 / 129_600),
    longest_run=Seconds(120.0),
    shortest_pause=Seconds(0.01),
)
LIMITS = Limits(
    lowest=radians(2),
    highest=radians(90),
    tolerance=radians(0.05),
    braking_time=Seconds(0.25),
    longest_search=Seconds(100.0),
)
FAULT_LIMITS = FaultLimits(longest_silence=Seconds(1.0), largest_drift=radians(0.5))


class TroubledGimbal(SimulatedGimbal):
    """A simulated gimbal that can be pushed, fall silent, or refuse to turn."""

    pushed_by = Radians(0.0)
    is_silent = False
    refuses = False

    @override
    def angle(self) -> Radians | None:
        self._answer()
        angle = super().angle()
        return None if angle is None else angle + self.pushed_by

    @override
    def move(self, off_nadir_angle: Radians, rate: RadiansPerSecond) -> None:
        self._answer()
        if self.refuses:
            raise DeviceError("the speed was not confirmed")
        super().move(off_nadir_angle, rate)

    @override
    def stop(self) -> None:
        self._answer()
        super().stop()

    @override
    def clear_fault(self) -> None:
        self._answer()
        super().clear_fault()

    def _answer(self) -> None:
        if self.is_silent:
            raise DeviceError("no answer")


class Bench:
    """One payload with only its gimbal, and the ground at hand."""

    def __init__(self, degrees: float, mechanics: Mechanics = MECHANICS) -> None:
        self.clock = SimulatedClock(Seconds(0.0), Seconds(0.0))
        self.gimbal = TroubledGimbal(mechanics, self.clock, radians(degrees))
        self.number = 0
        self.replies: list[CommandReply] = []
        self.start()

    def start(self, name: str = "first") -> None:
        devices = MotionDevices(
            gimbal=self.gimbal, clock=self.clock, limits=LIMITS, fault_limits=FAULT_LIMITS
        )
        self.loop = MotionLoop(devices, name)
        self.report = self.step()

    def step(self, *messages: MotionInput, after: Seconds = STEP) -> MotionReport:
        self.clock.advance(after)
        *replies, report = self.loop.step(messages)
        assert isinstance(report, MotionReport)
        self.replies = [reply for reply in replies if isinstance(reply, CommandReply)]
        assert len(self.replies) == len(replies)
        self.report = report
        return report

    def run(self, seconds: float) -> MotionReport:
        """Wait. A long time takes fewer steps in its middle, or the checks would take too long."""
        long_steps = max(0, int((Seconds(seconds) - Seconds(2.0)) / LONG_STEP))
        short_steps = round((Seconds(seconds) - LONG_STEP * long_steps) / STEP)
        first = short_steps // 2
        for step in (*[STEP] * first, *[LONG_STEP] * long_steps, *[STEP] * (short_steps - first)):
            self.step(after=step)
        return self.report

    def order(self, command: ModeCommand) -> str:
        self.number += 1
        self.step(
            GroundContact(received_at_uptime=self.clock.uptime()),
            ModeRequest(number=self.number, command=command),
        )
        (reply,) = self.replies
        assert reply.number == self.number == self.report.last_order
        assert (reply.outcome is Outcome.REFUSED) == bool(reply.reason)
        return reply.reason

    def known(self) -> Knowledge:
        return Knowledge(start=self.report.start, fault_number=self.report.last_fault)

    def ready(self, digest: str | None = DIGEST, lasts: float = 1000.0) -> MotionReport:
        expires_at = self.clock.uptime() + Seconds(lasts)
        return self.step(ObserverReady(settings_digest=digest, expires_at_uptime=expires_at))

    def finish(self, *processes: Process) -> MotionReport:
        order = self.report.mode_order
        assert order is not None
        return self.step(
            *(
                TaskFinished(process=process, start=self.report.start, mode_order=order)
                for process in processes
            )
        )

    def initialize(self) -> None:
        assert self.order(Initialize(known=self.known())) == ""
        self.finish(Process.OBSERVER, Process.COURIER)
        self.run(100.0)
        assert (self.report.mode, self.report.is_initialized) == (Mode.SAFE, True)
        assert self.report.off_nadir_angle is not None

    def kinds(self) -> list[FaultKind]:
        return [fault.kind for fault in self.report.faults]

    def degrees(self) -> float:
        return math.degrees(self.gimbal.true_angle())


@pytest.fixture(scope="module")
def initialized_degrees() -> float:
    bench = Bench(30.0)
    bench.initialize()
    return bench.degrees()


def test_an_initialization_finds_the_position_and_ends_in_safe_mode(
    initialized_degrees: float,
) -> None:
    assert initialized_degrees == pytest.approx(87)


@pytest.mark.parametrize("degrees", [2.0, 45.0, 88.0])
def test_a_stow_finds_ram_from_anywhere(degrees: float) -> None:
    bench = Bench(degrees)
    assert bench.order(Stow(known=bench.known())) == ""
    before = bench.degrees()
    for _ in range(300):
        bench.step(after=LONG_STEP)
        assert abs(bench.degrees() - before) <= 2 * float(LONG_STEP) + 1e-9
        before = bench.degrees()
    assert bench.report.is_stowed
    assert bench.report.mode is Mode.STOW
    assert bench.degrees() == pytest.approx(90, abs=0.05)
    assert bench.gimbal.stop_contacts() == 0
    assert bench.report.faults == ()


@pytest.mark.parametrize(
    ("degrees", "remembered", "longest", "touches_nadir"),
    [
        (90.0, 90.0, 4.0, False),
        (90.0, None, 4.0, False),
        (87.2, 86.9, 1.0, False),
        (45.0, 45.0, 43.0, False),
        (45.0, 90.0, 53.0, False),
        (90.0, 45.0, 4.0, False),
        (3.0, 90.0, 91.0, True),
    ],
)
def test_an_old_angle_only_makes_the_search_shorter(
    degrees: float, remembered: float | None, longest: float, *, touches_nadir: bool
) -> None:
    bench = Bench(degrees)
    if remembered is not None:
        bench.step(LastAngle(off_nadir_angle=radians(remembered)))
        assert bench.report.off_nadir_angle is None
    assert bench.order(Stow(known=bench.known())) == ""
    lowest = bench.degrees()
    for _ in range(round(longest / float(STEP))):
        bench.step()
        assert bench.report.mode is Mode.STOW
        if bench.report.off_nadir_angle is not None:
            break
        lowest = min(lowest, bench.degrees())
    assert bench.report.off_nadir_angle is not None
    assert (lowest < 0.1) == touches_nadir
    assert bench.run(100.0).is_stowed


@pytest.mark.parametrize(("short_by", "arrives"), [(0.0, True), (0.04, True), (0.2, False)])
def test_a_stow_ends_at_the_stop_if_the_tolerance_covers_the_foam(
    short_by: float, *, arrives: bool
) -> None:
    bench = Bench(80.0, replace(MECHANICS, ram_stop=radians(90 - short_by)))
    assert bench.order(Stow(known=bench.known())) == ""
    bench.run(200.0)
    assert bench.degrees() == pytest.approx(90 - short_by, abs=0.05)
    assert bench.report.is_stowed == arrives
    assert (bench.report.faults == ()) == arrives


def test_after_a_cut_motion_remembers_by_itself_that_the_gimbal_was_stowed() -> None:
    bench = Bench(80.0)
    bench.order(Stow(known=bench.known()))
    assert bench.run(60.0).is_stowed
    bench.step(LastAngle(off_nadir_angle=radians(10)))
    bench.gimbal.cut_power()
    bench.step()
    assert bench.order(Stow(known=bench.known())) == ""
    bench.run(2.0)
    assert bench.degrees() < 89


def test_a_stow_works_while_the_observer_is_frozen() -> None:
    bench = Bench(60.0)
    bench.ready(lasts=125.0)
    bench.initialize()
    assert bench.order(Observe(known=bench.known(), settings_digest=DIGEST)) == ""
    assert bench.report.mode is Mode.OBSERVING
    assert bench.report.problems == ()
    bench.run(30.0)
    assert [problem.text for problem in bench.report.problems] == [
        "the observer is silent while observing"
    ]
    assert bench.report.mode is Mode.OBSERVING
    assert bench.order(Stow(known=bench.known())) == ""
    assert bench.run(20.0).is_stowed


def test_nothing_moves_after_a_power_cut_until_the_ground_orders_it() -> None:
    bench = Bench(20.0)
    bench.order(Stow(known=bench.known()))
    bench.run(10.0)
    bench.gimbal.cut_power()
    where = bench.degrees()
    old = bench.known()
    bench.start("second")
    bench.run(60.0)
    assert (bench.report.mode, bench.degrees()) == (Mode.SAFE, where)
    assert bench.order(Stow(known=old)) == "the order is meant for another start of the payload"
    bench.run(1.0)
    assert bench.degrees() == where
    assert bench.order(Stow(known=bench.known())) == ""
    assert bench.run(100.0).is_stowed


def test_a_lost_position_ends_a_stow_but_not_the_next_one() -> None:
    bench = Bench(80.0)
    bench.order(Stow(known=bench.known()))
    bench.run(18.0)
    assert bench.report.off_nadir_angle is not None
    bench.gimbal.cut_power()
    bench.step()
    assert (bench.report.mode, bench.kinds()) == (Mode.SAFE, [GimbalFault.POSITION_LOST])
    assert bench.order(Stow(known=bench.known())) == ""
    assert bench.report.faults == ()
    assert bench.run(100.0).is_stowed


def test_a_position_lost_after_a_search_is_only_that() -> None:
    bench = Bench(80.0)
    bench.order(Stow(known=bench.known()))
    bench.run(105.0)
    assert bench.report.is_stowed
    bench.gimbal.cut_power()
    bench.step()
    assert bench.kinds() == [GimbalFault.POSITION_LOST]


def test_an_order_makes_the_motor_run_again() -> None:
    bench = Bench(80.0)
    bench.gimbal.switch_motor_off("overload")
    bench.run(1.0)
    (fault,) = bench.report.faults
    assert (fault.kind, fault.text, fault.count) == (GimbalFault.MOTOR_OFF, "overload", 1)
    assert "newer fault" in bench.order(Stow(known=Knowledge(start="first", fault_number=0)))
    assert bench.order(Stow(known=bench.known())) == ""
    assert bench.run(100.0).is_stowed
    bench.gimbal.switch_motor_off("overload again")
    bench.step()
    (fault,) = bench.report.faults
    assert (bench.report.mode, fault.number, fault.text) == (Mode.SAFE, 2, "overload again")


def test_one_lost_answer_neither_stops_a_stow_nor_a_search() -> None:
    for seconds in (2.0, 12.0):
        bench = Bench(80.0)
        bench.order(Stow(known=bench.known()))
        bench.run(seconds)
        before = bench.degrees()
        bench.gimbal.is_silent = True
        bench.step()
        assert bench.report.mode is Mode.STOW
        assert "no answer" in bench.report.problems[0].text
        bench.gimbal.is_silent = False
        bench.step()
        assert bench.report.problems == ()
        assert bench.degrees() != before or bench.report.is_stowed
        assert bench.run(100.0).is_stowed


def test_a_pause_after_one_lost_answer_is_no_silence() -> None:
    bench = Bench(30.0)
    bench.order(Stow(known=bench.known()))
    bench.gimbal.is_silent = True
    bench.step()
    bench.gimbal.is_silent = False
    bench.clock.advance(Seconds(5.0))
    assert (bench.step().mode, bench.report.faults) == (Mode.STOW, ())


def test_a_search_survives_a_short_silence() -> None:
    bench = Bench(30.0)
    bench.order(Stow(known=bench.known()))
    bench.run(10.0)
    bench.gimbal.is_silent = True
    bench.run(0.5)
    bench.gimbal.is_silent = False
    assert bench.run(80.0).is_stowed


def test_a_silent_gimbal_becomes_a_fault_and_can_be_used_again() -> None:
    bench = Bench(30.0)
    bench.order(Stow(known=bench.known()))
    bench.run(10.0)
    bench.gimbal.is_silent = True
    bench.run(0.9)
    assert bench.report.mode is Mode.STOW
    bench.run(5.0)
    (fault,) = bench.report.faults
    assert (fault.kind, fault.count, bench.report.mode) == (
        GimbalFault.GIMBAL_SILENT,
        1,
        Mode.SAFE,
    )
    assert "no answer" in fault.text
    bench.gimbal.is_silent = False
    bench.run(1.0)
    where = bench.degrees()
    bench.run(5.0)
    assert bench.degrees() == where
    assert bench.order(Stow(known=bench.known())) == ""
    assert bench.run(100.0).is_stowed


def test_a_stow_ordered_during_a_silence_has_time_to_begin() -> None:
    bench = Bench(30.0)
    bench.gimbal.is_silent = True
    bench.run(3.0)
    assert bench.kinds() == [GimbalFault.GIMBAL_SILENT]
    assert bench.order(Stow(known=bench.known())) == ""
    bench.run(0.9)
    assert (bench.report.mode, bench.report.faults) == (Mode.STOW, ())
    bench.gimbal.is_silent = False
    assert bench.run(100.0).is_stowed
    bench.gimbal.is_silent = True
    assert not bench.step().is_stowed
    bench.gimbal.is_silent = False
    assert bench.step().is_stowed


def test_a_lost_answer_does_not_make_a_motor_fail_again() -> None:
    bench = Bench(87.0)
    bench.initialize()
    bench.gimbal.switch_motor_off("overload")
    for _ in range(3):
        bench.step()
        bench.gimbal.is_silent = True
        bench.step()
        bench.gimbal.is_silent = False
    raw = Diagnose(known=bench.known(), step=TakeRawImages(count=2))
    assert bench.order(raw) == ""
    bench.run(1.0)
    (fault,) = bench.report.faults
    assert (fault.kind, fault.count, bench.gimbal.fault()) == (
        GimbalFault.MOTOR_OFF,
        1,
        "overload",
    )


def test_a_gimbal_that_takes_no_orders_becomes_a_fault() -> None:
    bench = Bench(87.0)
    bench.initialize()
    bench.gimbal.refuses = True
    bench.order(Stow(known=bench.known()))
    bench.run(0.5)
    assert bench.report.mode is Mode.STOW
    bench.run(1.0)
    assert (bench.report.mode, bench.kinds()) == (Mode.SAFE, [GimbalFault.GIMBAL_SILENT])
    assert "not confirmed" in bench.report.faults[0].text


def test_pushing_a_stowed_gimbal_is_a_danger_and_nothing_pushes_back() -> None:
    bench = Bench(80.0)
    bench.order(Stow(known=bench.known()))
    bench.run(30.0)
    where = bench.degrees()
    bench.gimbal.pushed_by = radians(-0.4)
    bench.run(1.0)
    assert (bench.report.mode, bench.report.is_stowed) == (Mode.STOW, False)
    bench.gimbal.pushed_by = radians(-0.6)
    bench.step()
    assert (bench.report.mode, bench.kinds()) == (Mode.SAFE, [Danger.UNORDERED_MOVEMENT])
    bench.run(5.0)
    assert (bench.report.last_fault, bench.degrees()) == (1, where)
    bench.gimbal.pushed_by = radians(-2.0)
    bench.run(5.0)
    (fault,) = bench.report.faults
    assert (fault.number, fault.count) == (2, 2)


def test_three_weeks_of_silence_are_one_danger() -> None:
    bench = Bench(87.0)
    bench.order(EnterStandby(known=bench.known()))
    bench.clock.advance(THREE_WEEKS - Seconds(1.0))
    assert bench.step().mode is Mode.STANDBY
    bench.run(5.0)
    assert (bench.report.mode, bench.report.contact_time_left) == (Mode.SAFE, Seconds(0.0))
    assert [(fault.kind, fault.count) for fault in bench.report.faults] == [(Danger.NO_CONTACT, 1)]
    assert bench.order(EnterStandby(known=bench.known())) == ""
    assert bench.report.contact_time_left > THREE_WEEKS - Seconds(1.0)
    bench.number += 1
    stow = ModeRequest(number=bench.number, command=Stow(known=bench.known()))
    bench.clock.advance(THREE_WEEKS)
    assert (bench.step(stow).mode, bench.report.last_fault) == (Mode.SAFE, 2)
    stow = ModeRequest(number=bench.number + 1, command=Stow(known=bench.known()))
    assert bench.step(stow).contact_time_left == THREE_WEEKS
    assert (bench.run(1.0).mode, bench.report.faults) == (Mode.STOW, ())
    bench.clock.advance(THREE_WEEKS)
    assert (bench.step().mode, bench.report.last_fault) == (Mode.SAFE, 4)


@pytest.mark.parametrize("received_at", [math.nan, math.inf, -math.inf, -5.0])
def test_a_contact_without_a_usable_time_does_not_count(received_at: float) -> None:
    bench = Bench(87.0)
    bench.run(10.0)
    before = bench.report.contact_time_left
    after = bench.step(GroundContact(received_at_uptime=Seconds(received_at))).contact_time_left
    assert after < before
    late = bench.step(GroundContact(received_at_uptime=Seconds(1e9)))
    assert late.contact_time_left == THREE_WEEKS


def test_an_initialization_names_who_did_not_answer() -> None:
    bench = Bench(87.0)
    bench.order(Initialize(known=bench.known()))
    bench.finish(Process.OBSERVER)
    bench.run(119.0)
    assert bench.report.mode is Mode.INITIALIZATION
    bench.run(1.0)
    assert (bench.report.mode, bench.report.is_initialized) == (Mode.SAFE, True)
    assert bench.kinds() == [OtherFault.COURIER_SILENT]


def test_a_reference_that_cannot_be_found_ends_a_stow_but_not_an_initialization() -> None:
    class Blind(TroubledGimbal):
        @override
        def angle(self) -> Radians | None:
            return None

    bench = Bench(87.0)
    bench.gimbal = Blind(MECHANICS, bench.clock, radians(40))
    bench.start("blind")
    bench.order(Initialize(known=bench.known()))
    bench.run(100.5)
    assert (bench.report.mode, bench.kinds()) == (
        Mode.INITIALIZATION,
        [GimbalFault.REFERENCE_NOT_FOUND],
    )
    assert bench.finish(Process.OBSERVER, Process.COURIER).mode is Mode.SAFE
    bench.order(Stow(known=bench.known()))
    assert (bench.run(99.0).mode, bench.report.faults) == (Mode.STOW, ())
    bench.run(2.0)
    assert (bench.report.mode, bench.report.last_fault) == (Mode.SAFE, 2)


def test_a_diagnosis_takes_one_slow_step_and_ends() -> None:
    bench = Bench(87.0)
    bench.initialize()
    step = SlowMove(off_nadir_angle=radians(80))
    assert bench.order(Diagnose(known=bench.known(), step=step)) == ""
    bench.run(5.0)
    assert (bench.report.mode, bench.report.step) == (Mode.DIAGNOSIS, step)
    assert bench.degrees() == pytest.approx(82, abs=0.2)
    assert bench.report.rate == pytest.approx(math.radians(-1), rel=0.1)
    bench.run(3.0)
    assert (bench.report.mode, bench.report.faults) == (Mode.SAFE, ())
    assert bench.degrees() == pytest.approx(80, abs=0.05)
    assert bench.order(Diagnose(known=bench.known(), step=TakeRawImages(count=2))) == ""
    assert bench.run(10.0).mode is Mode.DIAGNOSIS
    assert bench.finish(Process.OBSERVER).mode is Mode.SAFE


def test_a_diagnosis_searches_after_a_failed_initialization() -> None:
    bench = Bench(80.0)
    bench.order(Initialize(known=bench.known()))
    bench.gimbal.switch_motor_off("overload")
    bench.step()
    bench.finish(Process.OBSERVER, Process.COURIER)
    assert (bench.report.mode, bench.report.off_nadir_angle) == (Mode.SAFE, None)
    assert bench.order(Diagnose(known=bench.known(), step=FindReference())) == ""
    bench.run(18.0)
    assert (bench.report.mode, bench.degrees()) == (Mode.SAFE, pytest.approx(87))
    assert bench.report.off_nadir_angle is not None


def test_a_movement_that_never_arrives_is_a_fault() -> None:
    class Stuck(TroubledGimbal):
        @override
        def move(self, off_nadir_angle: Radians, rate: RadiansPerSecond) -> None:
            pass

    for diagnosis in (True, False):
        bench = Bench(87.0)
        bench.gimbal = Stuck(MECHANICS, bench.clock, radians(80))
        bench.start("stuck")
        bench.initialize()
        slow = Diagnose(known=bench.known(), step=SlowMove(off_nadir_angle=radians(50)))
        bench.order(slow if diagnosis else Stow(known=bench.known()))
        assert bench.run(299.0).faults == ()
        bench.run(1.5)
        assert (bench.report.mode, bench.kinds()) == (Mode.SAFE, [GimbalFault.NOT_ARRIVED])


def test_other_settings_end_observing() -> None:
    bench = Bench(87.0)
    bench.initialize()
    observe = Observe(known=bench.known(), settings_digest=DIGEST)
    assert "silent" in bench.order(observe)
    bench.ready()
    assert bench.order(observe) == ""
    assert bench.ready().mode is Mode.OBSERVING
    expires_at = bench.clock.uptime() + Seconds(100.0)
    other, same = (
        ObserverReady(settings_digest=digest, expires_at_uptime=expires_at)
        for digest in ("another digest", DIGEST)
    )
    assert (bench.step(other, same).mode, bench.kinds()) == (Mode.SAFE, [OtherFault.SETTINGS])


def test_a_camera_fault_ends_observing_but_no_stow() -> None:
    bench = Bench(87.0)
    bench.initialize()
    bench.ready()
    bench.order(Observe(known=bench.known(), settings_digest=DIGEST))
    broken = FaultNotice(
        kind=OtherFault.CAMERA, text="no image", noticed_at=bench.clock.uptime() + STEP
    )
    assert (bench.step(broken).mode, bench.kinds()) == (Mode.SAFE, [OtherFault.CAMERA])
    bench.order(Stow(known=bench.known()))
    heat = FaultNotice(kind=OtherFault.HEAT, text="", noticed_at=bench.clock.uptime() + STEP)
    assert bench.step(heat).mode is Mode.STOW
    assert bench.run(10.0).is_stowed


def test_an_unusable_angle_counts_as_no_answer() -> None:
    bench = Bench(87.0)
    bench.initialize()
    bench.gimbal.pushed_by = Radians(math.nan)
    assert "impossible angle" in bench.step().problems[0].text


@example(2.0, [(3, 1.0), (8, 2.0), (9, 1.0)])
@settings(max_examples=60, deadline=None)
@given(
    st.floats(2, 90),
    st.lists(st.tuples(st.integers(0, 11), st.floats(0.05, 20)), min_size=1, max_size=12),
)
def test_no_sequence_moves_a_gimbal_that_has_to_rest(
    degrees: float, events: list[tuple[int, float]]
) -> None:
    """A silent gimbal hears no stop, so it may turn until the first step that reaches it."""
    bench = Bench(degrees)
    bench.ready(lasts=1e6)
    for choice, seconds in events:
        known = bench.known()
        commands: tuple[ModeCommand, ...] = (
            EnterSafeMode(),
            EnterStandby(known=known),
            Initialize(known=known),
            Stow(known=known),
            Observe(known=known, settings_digest=DIGEST),
            Diagnose(known=known, step=FindReference()),
            Diagnose(known=known, step=SlowMove(off_nadir_angle=radians(degrees))),
        )
        was_silent = bench.gimbal.is_silent
        bench.gimbal.is_silent = was_silent and choice < len(commands)
        if was_silent and not bench.gimbal.is_silent:
            bench.step()
        if choice < len(commands):
            bench.order(commands[choice])
        elif choice == 7:
            bench.gimbal.switch_motor_off("overload")
        elif choice == 8:
            bench.gimbal.is_silent = not was_silent
            bench.step()
        elif choice == 9 and bench.report.mode_order is not None:
            bench.finish(Process.OBSERVER, Process.COURIER)
        elif choice == 10:
            bench.gimbal.cut_power()
        for _ in range(round(Seconds(seconds) / STEP)):
            before, was_resting = (
                bench.degrees(),
                bench.report.mode
                not in {
                    Mode.STOW,
                    Mode.INITIALIZATION,
                    Mode.DIAGNOSIS,
                },
            )
            is_silent = bench.gimbal.is_silent
            bench.step()
            assert not was_resting or is_silent or bench.degrees() == pytest.approx(before)
    assert bench.gimbal.stop_contacts() == 0
    assert bench.degrees() <= 90
