"""From what MAXI recorded to the attitude against level axes, in few points."""

import numpy as np
from numpy.typing import NDArray

from pact.bench.replay.samples import orbit_axes
from pact.bench.world.attitude import needed_points
from pact.bench.world.flight_records import RecordedAttitude
from pact.common.contracts.units import Degrees, Seconds

TOLERANCE = Degrees(0.02)
LONGEST_STEP = 5.0
TURNED_AWAY = np.radians(45)
ONE_TURN = 600.0
EVERY = 60


def _level_turns(states: NDArray[np.float64]) -> NDArray[np.float64]:
    """Find the quaternion that turns vectors on level axes into GCRF, for each state."""
    radial, along, across = np.moveaxis(orbit_axes(states), 1, 0)
    axes = np.stack([along, -across, -radial], axis=2)
    trace = np.trace(axes, axis1=1, axis2=2)
    skew = np.column_stack(
        [
            axes[:, 2, 1] - axes[:, 1, 2],
            axes[:, 0, 2] - axes[:, 2, 0],
            axes[:, 1, 0] - axes[:, 0, 1],
        ]
    )
    products = np.zeros((len(states), 4, 4))
    products[:, 0, 0] = 1 + trace
    products[:, 0, 1:] = products[:, 1:, 0] = skew
    products[:, 1:, 1:] = axes + axes.transpose(0, 2, 1) + (1 - trace)[:, None, None] * np.eye(3)
    largest = np.argmax(np.diagonal(products, axis1=1, axis2=2), axis=1)
    rows = products[np.arange(len(states)), largest]
    return rows / np.linalg.norm(rows, axis=1, keepdims=True)


def relative_turns(turns: NDArray[np.float64], states: NDArray[np.float64]) -> NDArray[np.float64]:
    """Express how the station was turned against level axes instead of the stars.

    Args:
        turns: One unit quaternion in each row, w, x, y, z, from the station's axes to GCRF.
        states: Where the station was at the same moments, as in `Samples`.

    Returns:
        One unit quaternion in each row, as `Attitude` describes it.
    """
    w, x, y, z = _level_turns(states).T
    inverse = np.array([[w, x, y, z], [-x, w, z, -y], [-y, -z, w, x], [-z, y, -x, w]])
    return np.einsum("ijn,nj->ni", inverse, turns)


def yaw_of(turns: NDArray[np.float64]) -> NDArray[np.float64]:
    """Find how far the nose is turned to starboard.

    Args:
        turns: One unit quaternion in each row, as `Attitude` describes it.

    Returns:
        For each row, an angle in radians between -pi and pi.
    """
    w, x, y, z = turns.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def turn_moments(moments: NDArray[np.float64], turns: NDArray[np.float64]) -> list[Seconds]:
    """Find when the station made a large turn.

    That is when its yaw passes 45 degrees, as when it begins or ends to fly tail first. Once, it
    pitched so far down that its yaw jumped. Crossings less than ten minutes apart are one turn.

    Args:
        moments: Seconds since 1970, about a minute apart.
        turns: One unit quaternion for each, as `Attitude` describes it.

    Returns:
        For each turn, the whole second of the last moment before the crossing, or the mean of
        several.
    """
    is_away = np.abs(yaw_of(turns)) > TURNED_AWAY
    crossings = np.floor(moments[:-1][is_away[1:] != is_away[:-1]])
    groups = np.split(crossings, np.nonzero(np.diff(crossings) >= ONE_TURN)[0] + 1)
    return [Seconds(float(np.mean(group))) for group in groups if len(group)]


def thin_out(moments: NDArray[np.float64], turns: NDArray[np.float64]) -> RecordedAttitude:
    """Keep only the points that even turning between them needs to stay within 0.02 degrees.

    Both sides of a gap of more than five seconds are kept, and the gap is marked as unseen.

    Args:
        moments: Seconds since 1970, rising.
        turns: One unit quaternion for each, as `Attitude` describes it.

    Returns:
        The points that remain, first and last included.

    Raises:
        ValueError: If there is no moment.
        RuntimeError: If the turns are not unit quaternions.
    """
    if not len(moments):
        raise ValueError("there is no attitude to thin out")
    is_unseen = np.append(np.diff(moments) > LONGEST_STEP, False)
    record = RecordedAttitude(moments=moments, turns=turns, is_unseen=is_unseen)
    is_needed = needed_points(record, is_unseen | np.roll(is_unseen, 1), TOLERANCE)
    return RecordedAttitude(
        moments=moments[is_needed], turns=turns[is_needed], is_unseen=is_unseen[is_needed]
    )
