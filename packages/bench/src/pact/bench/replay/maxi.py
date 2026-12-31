"""What MAXI, a telescope on the station, recorded about its flight once a second."""

import numpy as np
import satkit
from numpy.typing import NDArray

from pact.bench.replay.fits_table import read_table
from pact.bench.replay.samples import Samples

EPOCH = 946684800.0 - 5
TICKS = 256
SHIFTED_TICK = 205
LARGEST_STEP_ERROR = 2.0
STEP_ERROR_KEPT = 5.0
SPANS = (0.2, 3.0)
LENGTH_ERROR = 1e-3
HEIGHTS = (6.64e6, 6.94e6)
EVERY = 60.0


def frame_bias() -> NDArray[np.float64]:
    """Give the turn between the axes of J2000 and those of GCRF, 0.02 arc seconds at any time.

    Returns:
        A matrix. Rows of vectors on J2000 axes, times this, are on GCRF axes.
    """
    turn = satkit.frametransform.rotation(
        satkit.frame.EME2000, satkit.frame.GCRF, satkit.time.from_unixtime(0)
    )
    return np.array(turn.to_rotation_matrix()).T


def _steps(moments: NDArray[np.float64], states: NDArray[np.float64]) -> NDArray[np.float64]:
    """Measure how badly each step of about a second fits the speeds at its ends, in m."""
    spans = np.diff(moments)
    expected = (states[1:, 3:] + states[:-1, 3:]) / 2 * spans[:, None]
    errors = np.linalg.norm(np.diff(states[:, :3], axis=0) - expected, axis=1)
    return np.where((spans > SPANS[0]) & (spans < SPANS[1]), errors, 0)


def read_positions(data: bytes) -> Samples:
    """Read a day of the orbit that MAXI recorded (`.orb`), and correct its clock.

    The fraction of each time is a count of 1/256 s that was written as if it were milliseconds.
    Taken literally, places are up to 2 km off along the track.

    Args:
        data: The file, no longer compressed.

    Returns:
        About one state each minute, without those that fit their neighbors badly.

    Raises:
        ValueError: If the file cannot be read, or the corrected times do not fit the motion.
    """
    table = read_table(data)
    whole = np.floor(table["TIME"])
    moments = EPOCH + whole + np.round(1000 * (table["TIME"] - whole)) / TICKS
    states = 1000 * np.column_stack([table[name] for name in ("X", "Y", "Z", "vX", "vY", "vZ")])
    lengths = np.linalg.norm(states[:, :3], axis=1)
    order = np.argsort(moments, kind="stable")
    order = order[((lengths > HEIGHTS[0]) & (lengths < HEIGHTS[1]))[order]]
    moments, states = moments[order], states[order]
    errors = _steps(moments, states)
    if not len(errors) or np.percentile(errors, 99) > LARGEST_STEP_ERROR:
        raise ValueError("the times of MAXI's positions do not fit the motion")
    fits = errors <= STEP_ERROR_KEPT
    is_good = np.pad(fits, (0, 1), constant_values=True) & np.pad(
        fits, (1, 0), constant_values=True
    )
    moments, states = moments[is_good], states[is_good]
    wanted = np.arange(np.ceil(moments[0] / EVERY) * EVERY, moments[-1], EVERY)
    chosen = np.unique(np.searchsorted(moments, wanted))
    bias = frame_bias()
    return Samples(
        moments=moments[chosen],
        states=np.hstack([states[chosen, :3] @ bias, states[chosen, 3:] @ bias]),
    )


def read_turns(data: bytes) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Read a day of the attitude that MAXI recorded (`.iat`).

    One row in 55 carries a time that is shifted by up to 0.4 s, and always the same fraction of a
    second. Such rows are left out, and nothing is smoothed.

    Args:
        data: The file, no longer compressed.

    Returns:
        The moments in seconds since 1970, rising, and for each a unit quaternion as w, x, y, z. It
        turns a vector given on the station's axes (forward, starboard, down) into J2000.

    Raises:
        ValueError: If the file cannot be read, or holds no usable row.
    """
    table = read_table(data)
    times, turns = table["TIME"], np.roll(table["QPARAM"], 1, axis=1)
    lengths = np.linalg.norm(turns, axis=1)
    ticks = np.round((times - np.floor(times)) * TICKS)
    is_good = (np.abs(lengths - 1) < LENGTH_ERROR) & (ticks != SHIFTED_TICK)
    if not is_good.any():
        raise ValueError("MAXI's attitude has no usable row")
    moments, order = np.unique(times[is_good] + EPOCH, return_index=True)
    return moments, (turns[is_good] / lengths[is_good, None])[order]
