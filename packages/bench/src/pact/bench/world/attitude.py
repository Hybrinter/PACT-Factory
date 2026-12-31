"""How the experiment is turned in flight, as it would have been from February to July 2026.

`flown/attitude.csv` holds how the station was turned, as recorded on board. The station flies nose
down, and by how much changes in steps of about a degree. TAMU-SPIRIT holds the experiment turned
nose up by a fixed angle, which takes out the nominal pitch. All other changes reach the experiment.

`_MOUNT` is that fixed angle, as `hardware/carrier.toml` records it. In these months the station
flew less nose down than that, so the experiment points about 2 degrees nose up.
"""

import csv
import math
from bisect import bisect_right
from functools import cache
from pathlib import Path

from pact.common.contracts.orbit import Attitude
from pact.common.contracts.units import Radians, Seconds, Unitless

_RECORDED = Path(__file__).with_name("flown") / "attitude.csv"
_MOUNT = Radians(math.radians(7.99))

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


def _attitude_between(before: Attitude, after: Attitude, share: Unitless) -> Attitude:
    """Turn a share of the way to another attitude, the shorter way and about one axis.

    The speed is nearly even for small turns. In the recording, the largest is 22 degrees.
    """
    start, end = _turn(before), _turn(after)
    near = math.copysign(share, math.sumprod(start, end))
    w, x, y, z = ((1 - share) * one + near * other for one, other in zip(start, end, strict=True))
    length = math.hypot(w, x, y, z)
    return _attitude((w / length, x / length, y / length, z / length))


@cache
def _recorded() -> tuple[tuple[Seconds, Attitude], ...]:
    """Read how the station was turned."""
    with _RECORDED.open(encoding="utf-8", newline="") as file:
        rows = [tuple(map(float, row)) for row in list(csv.reader(file))[1:]]
    return tuple(
        (
            Seconds(moment),
            Attitude(
                yaw=Radians(math.radians(yaw)),
                pitch=Radians(math.radians(pitch)),
                roll=Radians(math.radians(roll)),
            ),
        )
        for moment, yaw, pitch, roll in rows
    )


def _on_the_mount(station: Attitude) -> Attitude:
    """Add the fixed turn of the mount to how the station is turned."""
    mount = Attitude(yaw=Radians(0.0), pitch=_MOUNT, roll=Radians(0.0))
    return _attitude(_both(_turn(station), _turn(mount)))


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
    share = (moment - before_at) / (after_at - before_at)
    return _on_the_mount(_attitude_between(before, after, share))
