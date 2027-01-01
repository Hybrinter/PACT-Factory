"""Turning between recorded attitudes, and between axes. Flight has its own way to do this."""

import numpy as np
from numpy.typing import NDArray

from pact.bench.world.flight_records import RecordedAttitude
from pact.common.contracts.orbit import Attitude
from pact.common.contracts.units import Degrees

NEARLY_ALIGNED = 0.99999


def turned_between(
    first: NDArray[np.float64], second: NDArray[np.float64], share: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Turn evenly from one attitude to another, by the shorter way.

    Args:
        first: One quaternion in each row, as w, x, y, z.
        second: The same number of rows.
        share: For each row, how much of the turn is done, from 0 to 1.

    Returns:
        One unit quaternion in each row.
    """
    cosine = np.einsum("ij,ij->i", first, second)
    second = np.where(cosine[:, None] < 0, -second, second)
    angle = np.arccos(np.clip(np.abs(cosine), 0, NEARLY_ALIGNED))
    is_near = np.abs(cosine) >= NEARLY_ALIGNED
    before = np.where(is_near, 1 - share, np.sin((1 - share) * angle))
    after = np.where(is_near, share, np.sin(share * angle))
    turned = before[:, None] * first + after[:, None] * second
    return turned / np.linalg.norm(turned, axis=1, keepdims=True)


def recorded_turns(attitude: RecordedAttitude, moments: NDArray[np.float64]) -> NDArray[np.float64]:
    """Find how the station was turned at any moments.

    Args:
        attitude: The recorded one.
        moments: Seconds since 1970 in UTC. Before the first record and after the last one, the
            nearest holds.

    Returns:
        One unit quaternion for each moment: w, x, y, z, as `Attitude` describes them.
    """
    last = len(attitude.moments) - 1
    after = np.clip(np.searchsorted(attitude.moments, moments), 1, max(last, 1))
    after = np.minimum(after, last)
    before = np.maximum(after - 1, 0)
    span = np.maximum(attitude.moments[after] - attitude.moments[before], 1e-9)
    share = np.clip((moments - attitude.moments[before]) / span, 0, 1)
    return turned_between(attitude.turns[before], attitude.turns[after], share)


def needed_points(
    record: RecordedAttitude, is_kept: NDArray[np.bool_], tolerance: Degrees
) -> NDArray[np.bool_]:
    """Pick the points that even turning between them needs to stay close to all others.

    Args:
        record: At least one point. Whether nothing was seen between two of them does not count.
        is_kept: For each point, whether it has to stay. The first and the last one always do.
        tolerance: How far any point may be off.

    Returns:
        For each point, whether it is needed. Each round keeps at least one more of them.

    Raises:
        RuntimeError: If a point that stays is off by itself, as when it is no unit quaternion.
    """
    is_kept = is_kept.copy()
    is_kept[[0, -1]] = True
    for _ in record.moments:
        few = RecordedAttitude(
            moments=record.moments[is_kept],
            turns=record.turns[is_kept],
            is_unseen=record.is_unseen[is_kept],
        )
        guesses = recorded_turns(few, record.moments)
        signs = np.sign(np.einsum("ij,ij->i", guesses, record.turns))[:, None]
        errors = np.degrees(2 * np.linalg.norm(guesses * signs - record.turns, axis=1))
        parts = np.cumsum(is_kept)
        order = np.lexsort((errors, parts))
        worst = order[np.append(np.diff(parts[order]) > 0, True)]
        wrong = worst[errors[worst] > tolerance]
        if not len(wrong):
            break
        if is_kept[wrong].any():
            raise RuntimeError("a turn of the attitude is no unit quaternion, or a moment repeats")
        is_kept[wrong] = True
    return is_kept


def turned_by(start: Attitude, yaw: Degrees, pitch: Degrees, roll: Degrees) -> Attitude:
    """Turn a body further: by yaw, then pitch, then roll, each about its own axes.

    Args:
        start: How it is turned now.
        yaw: Positive turns its front to starboard.
        pitch: Positive lifts its front.
        roll: Positive lowers its starboard side.

    Returns:
        The attitude after the three turns.
    """
    w, x, y, z = start.w, start.x, start.y, start.z
    c, s = np.cos(np.radians(float(yaw)) / 2), np.sin(np.radians(float(yaw)) / 2)
    w, x, y, z = w * c - z * s, x * c + y * s, y * c - x * s, z * c + w * s
    c, s = np.cos(np.radians(float(pitch)) / 2), np.sin(np.radians(float(pitch)) / 2)
    w, x, y, z = w * c - y * s, x * c - z * s, y * c + w * s, z * c + x * s
    c, s = np.cos(np.radians(float(roll)) / 2), np.sin(np.radians(float(roll)) / 2)
    w, x, y, z = w * c - x * s, x * c + w * s, y * c + z * s, z * c - y * s
    return Attitude(w=float(w), x=float(x), y=float(y), z=float(z))
