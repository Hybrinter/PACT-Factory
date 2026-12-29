"""A gimbal with a real angle, which flight software learns only from its encoder.

The stage starts and stops turning at once: how long the real one takes is not measured yet.
Between two orders its angle is a formula of time, so it does not matter how often anyone looks.
"""

import math
from dataclasses import dataclass
from typing import override

from pact.bench.world.clock import SimulatedClock
from pact.common.contracts.devices import DeviceError, Gimbal
from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds, Unitless


@dataclass(frozen=True, slots=True, kw_only=True)
class Mechanics:
    """What the simulated stage can and cannot do. All angles are off nadir.

    Attributes:
        nadir_stop: Where the hard stop near nadir is.
        ram_stop: Where the hard stop near ram is.
        reference: Where the encoder's mark is, fixed when the payload is mounted (HAR-005).
        highest_rate: The fastest it can turn.
        encoder_step: The smallest difference between two angles that the encoder can tell.
        longest_run: After this time without a pause, the controller switches the motor off.
        shortest_pause: A shorter rest counts as if the motor had run on. What the real controller
            counts is still open (HAR-006).
    """

    nadir_stop: Radians
    ram_stop: Radians
    reference: Radians
    highest_rate: RadiansPerSecond
    encoder_step: Radians
    longest_run: Seconds
    shortest_pause: Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class _Course:
    """One movement as it was ordered.

    `way` is how far the stage turns until it reaches `end`, reversals included. It is infinite for
    a search that can never find the mark. `pushes` means that the target lies behind a hard stop,
    so that the motor goes on after `end`. `direction` is 1 towards ram and -1 towards nadir.
    """

    began_at: Seconds
    start: Radians
    direction: Unitless
    rate: RadiansPerSecond
    way: Radians
    end: Radians
    is_search: bool
    pushes: bool


def _are_equal(one: Radians, other: Radians) -> bool:
    """Compare two angles, but forgive the rounding of the formulas here."""
    return abs(one - other) < Radians(1e-9)


def _reflect(angle: Radians, mechanics: Mechanics) -> Radians:
    """Fold an angle back into the range, as if the stage turned round at each hard stop."""
    span = mechanics.ram_stop - mechanics.nadir_stop
    beyond = (angle - mechanics.nadir_stop) % (span * 2)
    return mechanics.nadir_stop + min(beyond, span * 2 - beyond)


def _way_to_reference(start: Radians, direction: Unitless, mechanics: Mechanics) -> Radians:
    """Measure how far a search turns until the mark passes, infinitely far if it never does."""
    if not mechanics.nadir_stop <= mechanics.reference <= mechanics.ram_stop:
        return Radians(math.inf)
    straight = (mechanics.reference - start) * direction
    if straight >= Radians(0.0):
        return straight
    stop = mechanics.ram_stop if direction > 0 else mechanics.nadir_stop
    return abs(stop - start) + abs(stop - mechanics.reference)


class SimulatedGimbal(Gimbal):
    """Turns as time passes, and remembers contacts with a hard stop."""

    def __init__(self, mechanics: Mechanics, clock: SimulatedClock, true_angle: Radians) -> None:
        """Power the stage up at rest. It does not know its angle yet.

        Args:
            mechanics: Its limits.
            clock: Moves it.
            true_angle: Where it rests.

        Raises:
            ValueError: If a limit is not positive or not finite, or the angle is not between the
                two stops.
        """
        limits = (
            mechanics.highest_rate,
            mechanics.encoder_step,
            mechanics.longest_run,
            mechanics.shortest_pause,
        )
        if not all(0 < float(limit) < math.inf for limit in limits):
            raise ValueError(f"the limits of a stage have to be positive and finite: {mechanics}")
        has_range = 0 < float(mechanics.ram_stop - mechanics.nadir_stop) < math.inf
        if not has_range or not mechanics.nadir_stop <= true_angle <= mechanics.ram_stop:
            raise ValueError(f"a stage cannot rest at {true_angle} with {mechanics}")
        self._mechanics = mechanics
        self._clock = clock
        self._angle = true_angle
        self._course: _Course | None = None
        self._running_since = clock.elapsed()
        self._resting_since = Seconds(-math.inf)
        self._knows_reference = False
        self._fault: str | None = None
        self._stop_contacts = 0
        self._touched_stop: Radians | None = None

    def true_angle(self) -> Radians:
        """Look at the real angle, which flight software cannot know.

        Returns:
            The off-nadir angle now.
        """
        self._catch_up()
        return self._angle

    def stop_contacts(self) -> int:
        """Count how often the stage ran into a hard stop, except while searching for its reference.

        A stow rests against the stop near ram (SAF-003), so a movement that ends exactly there does
        not count. One that ends exactly at the other stop does. Pushing on against the same stop is
        one contact, however often it is ordered.

        Returns:
            The number since the simulation began; a safe run has 0.
        """
        self._catch_up()
        return self._stop_contacts

    def cut_power(self) -> None:
        """Hold the present angle, and forget the reference and any fault (SAF-006)."""
        self.stop()
        self._knows_reference = False
        self._fault = None

    def switch_motor_off(self, reason: str) -> None:
        """Protect the motor as the controller would, which is a fault (SAF-010).

        Args:
            reason: What `fault` says until it is cleared.
        """
        self.stop()
        self._fault = reason

    @override
    def angle(self) -> Radians | None:
        self._catch_up()
        if not self._knows_reference:
            return None
        step = self._mechanics.encoder_step
        return step * round(self._angle / step)

    @override
    def find_reference(self, rate: RadiansPerSecond) -> None:
        if not 0 < abs(float(rate)) < math.inf:
            raise ValueError(f"cannot search at {rate} rad/s")
        self._catch_up()
        self._require_no_fault()
        direction = math.copysign(1.0, float(rate))
        self._begin(
            _Course(
                began_at=self._clock.elapsed(),
                start=self._angle,
                direction=direction,
                rate=min(abs(rate), self._mechanics.highest_rate),
                way=_way_to_reference(self._angle, direction, self._mechanics),
                end=self._mechanics.reference,
                is_search=True,
                pushes=False,
            )
        )

    @override
    def move(self, off_nadir_angle: Radians, rate: RadiansPerSecond) -> None:
        if not 0 < float(rate) < math.inf or not math.isfinite(float(off_nadir_angle)):
            raise ValueError(f"cannot move to {off_nadir_angle} rad at {rate} rad/s")
        self._catch_up()
        self._require_no_fault()
        if not self._knows_reference:
            raise DeviceError("the gimbal has not found its reference mark yet")
        end = max(self._mechanics.nadir_stop, min(self._mechanics.ram_stop, off_nadir_angle))
        self._begin(
            _Course(
                began_at=self._clock.elapsed(),
                start=self._angle,
                direction=math.copysign(1.0, float(end - self._angle)),
                rate=min(rate, self._mechanics.highest_rate),
                way=abs(end - self._angle),
                end=end,
                is_search=False,
                pushes=end != off_nadir_angle,
            )
        )

    @override
    def stop(self) -> None:
        self._catch_up()
        if self._course is not None:
            self._rest(self._clock.elapsed())

    @override
    def fault(self) -> str | None:
        self._catch_up()
        return self._fault

    @override
    def clear_fault(self) -> None:
        self.stop()
        self._fault = None

    def _require_no_fault(self) -> None:
        """Refuse to turn while the motor is switched off."""
        if self._fault is not None:
            raise DeviceError(f"the gimbal's motor is off: {self._fault}")

    def _begin(self, course: _Course) -> None:
        """Replace the present movement. The motor's time goes on unless there was a pause."""
        if self._course is not None:
            self._resting_since = course.began_at
        elif course.began_at - self._resting_since >= self._mechanics.shortest_pause:
            self._running_since = course.began_at
        self._course = course

    def _rest(self, since: Seconds) -> None:
        """End the present movement. `since` is when the stage last turned."""
        self._course = None
        self._resting_since = since

    def _catch_up(self) -> None:
        """Work out all that has happened since the movement began."""
        course = self._course
        if course is None:
            return
        switches_off_at = self._running_since + self._mechanics.longest_run
        now = self._clock.elapsed()
        turned = course.rate * max(Seconds(0.0), min(now, switches_off_at) - course.began_at)
        has_arrived = turned >= course.way or _are_equal(turned, course.way)
        self._angle = (
            course.end
            if has_arrived
            else _reflect(course.start + turned * course.direction, self._mechanics)
        )
        self._note_contact(course)
        if has_arrived and not course.pushes:
            self._knows_reference = self._knows_reference or course.is_search
            took = Seconds(float(course.way) / float(course.rate))
            arrived_at = min(now, course.began_at + took)
            self._rest(arrived_at if took > Seconds(0.0) else self._resting_since)
        elif now >= switches_off_at:
            self._rest(switches_off_at)
            self._fault = "the motor ran for too long without a pause"

    def _note_contact(self, course: _Course) -> None:
        """Count a contact when a move reaches a stop, and forget it when the stage has left."""
        stops = (self._mechanics.nadir_stop, self._mechanics.ram_stop)
        reached = next((stop for stop in stops if _are_equal(self._angle, stop)), None)
        if reached != self._touched_stop:
            self._touched_stop = None
        is_stow = reached == self._mechanics.ram_stop and not course.pushes
        is_end = _are_equal(self._angle, course.end) and not course.is_search and not is_stow
        if reached is not None and is_end and self._touched_stop is None:
            self._stop_contacts += 1
            self._touched_stop = reached
