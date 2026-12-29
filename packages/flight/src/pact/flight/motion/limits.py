"""How far and how fast the gimbal may turn. No command and no setting can change this.

**Every movement goes through `limit_move`,** except the search for the reference mark, which does
not know its angle and may touch a hard stop (SAF-009). Where the mark lies only decides which way
the search begins, so an error there does no harm. It keeps the target within the range, and
lowers the rate near both ends, so that a stop at any moment ends within the range plus a small
tolerance.

The rate near an end is a quarter of that from which a stop would just fit. The gimbal obeys late:
while the orders get slower, it still follows older and faster ones. In theory it never overshoots
if the factor is e, about 2.7, for a pure dead time, and 4 for a pure lag. This holds for a stage
that reacts after a dead time and then approaches the ordered rate evenly. A bench test has to show
that the real one does, without ringing or creeping on after a stop.
"""

import math
from dataclasses import dataclass

from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds

OBSERVING_RATE = RadiansPerSecond(math.radians(3))
STOW_RATE = RadiansPerSecond(math.radians(2))
SEARCH_RATE = RadiansPerSecond(math.radians(1))
DIAGNOSIS_RATE = RadiansPerSecond(math.radians(1))
SLOWEST_RATE = RadiansPerSecond(math.radians(0.01))
BRAKING_FACTOR = 4
REFERENCE = Radians(math.radians(87))
NEAR_REFERENCE = Radians(math.radians(1))
LOOK_BACK = Radians(math.radians(5))
LONGEST_INITIALIZATION = Seconds(120.0)
LONGEST_DIAGNOSIS = Seconds(300.0)
LONGEST_STOW = Seconds(300.0)


@dataclass(frozen=True, slots=True, kw_only=True)
class Limits:
    """The range that the hardware can take without harm, as measured on the real stage.

    Attributes:
        lowest: The smallest off-nadir angle.
        highest: The largest one, which is that of a stow (SAF-003).
        tolerance: How far from an angle still counts as being there; at least a few counts of the
            encoder. The hard stops lie at both ends of the range, and a stow ends against the foam
            on one (SAF-003), so this also has to cover how far short of ram that holds the cameras.
        braking_time: The sum of all delays, times how much faster than ordered the gimbal may turn.
            The delays are the age of a reading, the longest step, even if an answer is lost, and
            the dead time and lag with which the gimbal obeys a new rate or a stop.
        longest_search: How long finding the reference may take before it counts as failed. It has
            to fit into `LONGEST_INITIALIZATION`.
    """

    lowest: Radians
    highest: Radians
    tolerance: Radians
    braking_time: Seconds
    longest_search: Seconds

    def __post_init__(self) -> None:
        """Refuse limits that would not limit anything.

        Raises:
            ValueError: If a value is not finite, the range is not wider than twice the tolerance,
                another value is not positive, a search takes longer than an initialization, or the
                rate ordered at an end of the range is wrong.
                Below `SLOWEST_RATE`, the driver would raise it. Above half of `SEARCH_RATE`, a
                gimbal that obeys late could arrive faster than it may touch a hard stop.
        """
        others = (self.tolerance, self.braking_time, self.longest_search)
        is_usable = (
            math.isfinite(self.lowest)
            and math.isfinite(self.highest)
            and all(0 < float(other) < math.inf for other in others)
            and self.highest - self.lowest > self.tolerance * 2
            and self.longest_search < LONGEST_INITIALIZATION
            and SLOWEST_RATE <= rate_near_end(Radians(0.0), self) <= SEARCH_RATE * 0.5
        )
        if not is_usable:
            raise ValueError(f"these limits do not protect the gimbal: {self}")


@dataclass(frozen=True, slots=True, kw_only=True)
class Move:
    """A movement for the gimbal. Only one that `limit_move` returned is safe to order.

    Attributes:
        off_nadir_angle: Where it ends.
        rate: The highest speed on the way; always positive.
    """

    off_nadir_angle: Radians
    rate: RadiansPerSecond


def rate_near_end(room: Radians, limits: Limits) -> RadiansPerSecond:
    """Find how fast the gimbal may turn at some distance from an end of the range.

    Args:
        room: The distance to the nearest end; 0 outside the range.
        limits: Those of the gimbal.

    Returns:
        A rate that falls with the distance. Because of the tolerance it is never 0, so the gimbal
        arrives, and can come back from outside.
    """
    return (room + limits.tolerance) / (limits.braking_time * BRAKING_FACTOR)


def limit_move(
    wanted: Move, angle: Radians, highest_rate: RadiansPerSecond, limits: Limits
) -> Move | None:
    """Make a movement safe. Call it at every step, with the angle just read.

    The rate does not depend on the direction. The driver sends a new rate before a new target, so
    after a reversal the gimbal briefly turns at the new rate towards the old target.

    Args:
        wanted: Any target and any rate.
        angle: Where the gimbal is now, off nadir.
        highest_rate: That of the present mode, such as `STOW_RATE`.
        limits: Those of the gimbal.

    Returns:
        The nearest target within the range, at the lowest of the wanted rate, the highest rate and
        that of `rate_near_end`; or nothing if an angle is not finite or a rate is not positive and
        finite. The gimbal then has to stop.
    """
    angles = (wanted.off_nadir_angle, angle)
    rates = (wanted.rate, highest_rate)
    if not all(math.isfinite(value) for value in angles):
        return None
    if not all(0 < float(rate) < math.inf for rate in rates):
        return None
    room = max(Radians(0.0), min(angle - limits.lowest, limits.highest - angle))
    return Move(
        off_nadir_angle=min(max(wanted.off_nadir_angle, limits.lowest), limits.highest),
        rate=min(*rates, rate_near_end(room, limits)),
    )


def flight_limits() -> Limits:
    """Give the limits of the real gimbal. They still have to be measured.

    Returns:
        The same values every time.
    """
    raise NotImplementedError
