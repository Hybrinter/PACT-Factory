"""How the experiment is turned in flight, as it would have been from February to July 2026.

`flown/attitude.csv` holds how the station was turned, as recorded on board. The station flies nose
down, and by how much changes in steps of about a degree. The mount holds the experiment with a
fixed turn that takes out the median. All other changes reach the experiment.

`_MOUNT` is that fixed turn: the median pitch of the station in these months, with the sign changed.
"""

import csv
import math
from bisect import bisect_right
from functools import cache
from pathlib import Path

from pact.common.contracts.orbit import Attitude
from pact.common.contracts.units import Radians, Seconds, Unitless

_RECORDED = Path(__file__).with_name("flown") / "attitude.csv"
_MOUNT = Radians(math.radians(6.13))

type _Turn = tuple[Unitless, Unitless, Unitless, Unitless]


def _both(first: _Turn, second: _Turn) -> _Turn:
    """Join two turns. The second one is about the axes that the first one left."""
    a, b, c, d = first
    e, f, g, h = second
    return (
        a * e - b * f - c * g - d * h,
        a * f + b * e + c * h - d * g,
        a * g - b * h + c * e + d * f,
        a * h + b * g - c * f + d * e,
    )


def _turn(attitude: Attitude) -> _Turn:
    """Write an attitude as a quaternion."""
    yaw, pitch, roll = (float(angle) / 2 for angle in (attitude.yaw, attitude.pitch, attitude.roll))
    yawed = (math.cos(yaw), 0.0, 0.0, math.sin(yaw))
    pitched = (math.cos(pitch), 0.0, math.sin(pitch), 0.0)
    return _both(_both(yawed, pitched), (math.cos(roll), math.sin(roll), 0.0, 0.0))


def _attitude(turn: _Turn) -> Attitude:
    """Read the three angles from a quaternion."""
    w, x, y, z = turn
    return Attitude(
        yaw=Radians(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))),
        pitch=Radians(math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))),
        roll=Radians(math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))),
    )


def attitude_between(before: Attitude, after: Attitude, share: Unitless) -> Attitude:
    """Turn a part of the way from one attitude to another, by the shorter way.

    Args:
        before: Where the turn starts.
        after: Where it ends. For half a turn or nearly so, the way is not known well.
        share: How much of the way, from 0 to 1.

    Returns:
        One reached at a nearly even speed, about an axis that stays the same.
    """
    start, end = _turn(before), _turn(after)
    near = math.copysign(share, math.sumprod(start, end))
    w, x, y, z = ((1 - share) * one + near * other for one, other in zip(start, end, strict=True))
    length = math.hypot(w, x, y, z)
    return _attitude((w / length, x / length, y / length, z / length))


@cache
def _recorded() -> tuple[tuple[Seconds, Attitude], ...]:
    """Read how the station was turned, and add the fixed turn of the mount."""
    mount = _turn(Attitude(yaw=Radians(0.0), pitch=_MOUNT, roll=Radians(0.0)))
    with _RECORDED.open(encoding="utf-8", newline="") as file:
        rows = [tuple(map(float, row)) for row in list(csv.reader(file))[1:]]
    return tuple(
        (
            Seconds(moment),
            _attitude(
                _both(
                    _turn(
                        Attitude(
                            yaw=Radians(math.radians(yaw)),
                            pitch=Radians(math.radians(pitch)),
                            roll=Radians(math.radians(roll)),
                        )
                    ),
                    mount,
                )
            ),
        )
        for moment, yaw, pitch, roll in rows
    )


def true_attitude(moment: Seconds) -> Attitude:
    """Tell how the experiment is really turned, whatever the payload knows about it.

    Args:
        moment: In true UTC, from February to July 2026.

    Returns:
        The attitude, within 0.05 degrees of the recording.

    Raises:
        ValueError: If nothing was recorded for this moment.
    """
    recorded = _recorded()
    if not recorded[0][0] <= moment <= recorded[-1][0]:
        raise ValueError(f"no attitude was recorded at {moment}")
    last = len(recorded) - 1
    following = bisect_right(recorded, moment, 1, last, key=lambda entry: entry[0])
    (before_at, before), (after_at, after) = recorded[following - 1], recorded[following]
    return attitude_between(before, after, (moment - before_at) / (after_at - before_at))
