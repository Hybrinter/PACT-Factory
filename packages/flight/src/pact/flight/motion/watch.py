"""What `motion` remembers about the gimbal from step to step, and what it concludes from it."""

import math
from dataclasses import dataclass, replace
from enum import StrEnum

from pact.common.contracts.devices import DeviceError, Gimbal
from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds
from pact.flight.motion.limits import Limits, Move


class Order(StrEnum):
    """What the gimbal can be told besides a `Move`. `NOTHING` leaves it alone.

    `FIND_REFERENCE` searches towards the stow, and `LOOK_BACK` away from it.
    """

    NOTHING = "nothing"
    STOP = "stop"
    FIND_REFERENCE = "find_reference"
    LOOK_BACK = "look_back"


SEARCHES = frozenset({Order.FIND_REFERENCE, Order.LOOK_BACK})


@dataclass(frozen=True, slots=True, kw_only=True)
class FaultLimits:
    """How much of a disturbance of the gimbal is still none of its faults (SAF-011).

    Attributes:
        longest_silence: How long it may fail to answer or to take orders.
        largest_drift: How far its angle may change at rest, before that counts as a movement that
            nobody ordered. Has to be clearly above the noise of the encoder (SAF-024).
    """

    longest_silence: Seconds
    largest_drift: Radians

    def __post_init__(self) -> None:
        """Refuse limits with which a fault would never be noticed, or always.

        Raises:
            ValueError: If a value is not positive and finite.
        """
        values = (float(self.longest_silence), float(self.largest_drift))
        if not all(0 < value < math.inf for value in values):
            raise ValueError(f"these limits tell no fault from a disturbance: {self}")


def flight_fault_limits() -> FaultLimits:
    """Give the limits for the real gimbal. They still have to be measured and settled.

    Returns:
        The same values every time.
    """
    raise NotImplementedError


@dataclass(frozen=True, slots=True, kw_only=True)
class Reading:
    """One complete answer of the gimbal.

    Attributes:
        angle: Where it is, or nothing if it has no reference yet.
        motor_fault: Why its motor is off, or nothing if it is not.
    """

    angle: Radians | None
    motor_fault: str | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Watch:
    """The recent past of the gimbal.

    Attributes:
        angle: From the newest answer, or nothing if it had no reference then.
        rate: How fast the angle changed between the last two answers; 0 if that is not known.
        measured_at: When the newest answer came, or when `motion` started.
        failed_since: The first of the latest steps in a row in which the gimbal did not answer or
            did not take its order; nothing if the last step went well.
        failed_for: How long after that the latest of these steps was; 0 if the last went well.
        trouble: What went wrong in that step; empty if all is well.
        running: The last order that the gimbal took since the mode began. `NOTHING` if none.
        stopped_since: Since when it has been told only to stop, even if it did not take that, or
            nothing if it may turn.
        rest_angle: Where it came to rest after that, or nothing if it still had time to brake.
    """

    angle: Radians | None
    rate: RadiansPerSecond
    measured_at: Seconds
    failed_since: Seconds | None
    failed_for: Seconds
    trouble: str
    running: Move | Order
    stopped_since: Seconds | None
    rest_angle: Radians | None


def first_watch(uptime: Seconds) -> Watch:
    """Begin without any knowledge. The gimbal may still be turning from before.

    Args:
        uptime: The present, since the computer started.

    Returns:
        A watch whose times all begin now.
    """
    return Watch(
        angle=None,
        rate=RadiansPerSecond(0.0),
        measured_at=uptime,
        failed_since=None,
        failed_for=Seconds(0.0),
        trouble="",
        running=Order.NOTHING,
        stopped_since=None,
        rest_angle=None,
    )


def read(gimbal: Gimbal) -> Reading:
    """Ask the gimbal for everything once.

    Args:
        gimbal: Real or simulated.

    Returns:
        The angle and the state of the motor, a moment apart.

    Raises:
        DeviceError: If it does not answer, or the angle is not a finite number.
    """
    angle = gimbal.angle()
    if angle is not None and not math.isfinite(angle):
        raise DeviceError(f"the gimbal gave an impossible angle: {angle}")
    return Reading(angle=angle, motor_fault=gimbal.fault())


def take_reading(watch: Watch, reading: Reading, uptime: Seconds, limits: Limits) -> Watch:
    """Add an answer.

    Args:
        watch: Before it.
        reading: The newest answer.
        uptime: When it was asked for.
        limits: Those of the gimbal.

    Returns:
        A watch with the new angle and rate. Once the gimbal has had time to brake, it also holds
        where it rests.
    """
    passed = uptime - watch.measured_at
    rate = RadiansPerSecond(0.0)
    if watch.angle is not None and reading.angle is not None and passed > Seconds(0.0):
        rate = (reading.angle - watch.angle) / passed
    has_braked = (
        watch.stopped_since is not None and uptime - watch.stopped_since >= limits.braking_time
    )
    rest_angle = watch.rest_angle if watch.rest_angle is not None else reading.angle
    return replace(
        watch,
        angle=reading.angle,
        rate=rate,
        measured_at=uptime,
        rest_angle=rest_angle if has_braked and reading.angle is not None else None,
    )


def has_drifted(watch: Watch, fault_limits: FaultLimits) -> bool:
    """Tell whether the gimbal moved although it had been told to stop (SAF-024).

    Args:
        watch: After the newest answer.
        fault_limits: Those of the gimbal.

    Returns:
        True if the angle is further from where the gimbal came to rest than `largest_drift`. False
        whenever this cannot be known, such as without a reference.
    """
    if watch.angle is None or watch.rest_angle is None:
        return False
    return abs(watch.angle - watch.rest_angle) > fault_limits.largest_drift


def rest_anew(watch: Watch, uptime: Seconds) -> Watch:
    """Begin to measure the rest again, after a movement that nobody ordered.

    Args:
        watch: Of a gimbal that has drifted.
        uptime: The present, since the computer started.

    Returns:
        A watch that gives the gimbal time to brake once more. So each push is one danger, and a
        movement that goes on is found again and again.
    """
    return replace(watch, stopped_since=uptime, rest_angle=None)


def forgive(watch: Watch) -> Watch:
    """Forget what the gimbal ran and which failures it had, because a new mode begins.

    Args:
        watch: From the mode before.

    Returns:
        A watch in which a silent gimbal has its whole time again to begin to answer.
    """
    return replace(
        watch, running=Order.NOTHING, failed_since=None, failed_for=Seconds(0.0), trouble=""
    )


def note_success(watch: Watch, order: Move | Order, uptime: Seconds) -> Watch:
    """Remember a step in which the gimbal answered and took its order.

    Args:
        watch: After the newest answer.
        order: What it was told.
        uptime: The present, since the computer started.

    Returns:
        A watch without trouble. `NOTHING` changes neither what is running nor since when it rests.
    """
    worked = replace(watch, failed_since=None, failed_for=Seconds(0.0), trouble="")
    if order is Order.NOTHING:
        return worked
    is_stop = order is Order.STOP
    since = uptime if watch.stopped_since is None else watch.stopped_since
    return replace(
        worked,
        running=order,
        stopped_since=since if is_stop else None,
        rest_angle=watch.rest_angle if is_stop else None,
    )


def note_failure(watch: Watch, order: Move | Order, trouble: str, uptime: Seconds) -> Watch:
    """Remember a step in which the gimbal did not answer, or did not take its order.

    Args:
        watch: Before the failure.
        order: What it was told, perhaps in vain. It may have obeyed, although no answer came.
        trouble: One sentence for the operator.
        uptime: The present, since the computer started.

    Returns:
        A watch that remembers the first failure in a row. After a lost order to turn, the gimbal
        may be turning. After a lost order to stop, it still has to be at rest soon.
    """
    may_turn = order not in {Order.NOTHING, Order.STOP}
    is_first_stop = order is Order.STOP and watch.stopped_since is None
    stopped_since = uptime if is_first_stop else watch.stopped_since
    failed_since = uptime if watch.failed_since is None else watch.failed_since
    return replace(
        watch,
        failed_since=failed_since,
        failed_for=uptime - failed_since,
        trouble=watch.trouble or trouble,
        running=Order.NOTHING if may_turn else watch.running,
        stopped_since=None if may_turn else stopped_since,
        rest_angle=None if may_turn else watch.rest_angle,
    )
