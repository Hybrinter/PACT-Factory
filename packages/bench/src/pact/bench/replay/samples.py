"""Measured or predicted flights of the station, and how far two of them are apart."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Samples:
    """Where the station was, or was expected to be.

    Attributes:
        moments: Seconds since 1970 in UTC, rising.
        states: One row for each moment: x, y, z in m and their speeds in m/s, on GCRF axes.
    """

    moments: NDArray[np.float64]
    states: NDArray[np.float64]


class RunAll(Protocol):
    """Applies a function to every task and gives the results in order, perhaps side by side."""

    def __call__[Task, Result](
        self, function: Callable[[Task], Result], tasks: Iterable[Task], /
    ) -> Iterable[Result]:
        """Work on all tasks.

        Args:
            function: What to do with one task.
            tasks: Any number of them.

        Returns:
            One result for each task, in the order of the tasks.
        """
        ...


def one_by_one[Task, Result](
    function: Callable[[Task], Result], tasks: Iterable[Task], /
) -> list[Result]:
    """Work on every task in this process.

    Args:
        function: What to do with one task.
        tasks: Any number of them.

    Returns:
        One result for each task, in the order of the tasks.
    """
    return [function(task) for task in tasks]


def orbit_axes(states: NDArray[np.float64]) -> NDArray[np.float64]:
    """Find the axes of the orbit at each state.

    Args:
        states: One row for each moment, as in `Samples`.

    Returns:
        For each state, three unit vectors in rows: radial, along the orbit and across it.
    """
    radial = states[:, :3] / np.linalg.norm(states[:, :3], axis=1, keepdims=True)
    across = np.cross(states[:, :3], states[:, 3:])
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    return np.stack([radial, np.cross(across, radial), across], axis=1)


def misses(states: NDArray[np.float64], points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Measure how far points lie from where the station is, along its curved track.

    Args:
        states: Where it is, one row for each moment, as in `Samples`.
        points: The same number of rows; only x, y and z count.

    Returns:
        For each row, the distance in m: upwards, forward along the orbit, and across it.
    """
    distance = np.linalg.norm(states[:, :3], axis=1)
    upwards, forward, across = np.einsum("nij,nj->in", orbit_axes(states), points[:, :3])
    return np.column_stack(
        [
            np.linalg.norm(points[:, :3], axis=1) - distance,
            distance * np.arctan2(forward, upwards),
            distance * np.arctan2(across, np.hypot(upwards, forward)),
        ]
    )


def between_samples(samples: Samples, moments: NDArray[np.float64]) -> NDArray[np.float64]:
    """Interpolate a flight with the cubic curve that fits position and speed at both ends.

    With a sample every minute, this is exact to about half a meter.

    Args:
        samples: At least two.
        moments: Seconds since 1970 in UTC, from the first to the last sample.

    Returns:
        One row for each moment, as in `Samples`.
    """
    after = np.clip(np.searchsorted(samples.moments, moments), 1, len(samples.moments) - 1)
    first, last = samples.states[after - 1], samples.states[after]
    span = (samples.moments[after] - samples.moments[after - 1])[:, None]
    share = (moments - samples.moments[after - 1])[:, None] / span
    step = last[:, :3] - first[:, :3]
    bend = first[:, 3:] * span - step
    unbend = step - last[:, 3:] * span
    rest = 1 - share
    places = first[:, :3] + share * step + share * rest * (rest * bend + share * unbend)
    speeds = step + (rest - share) * (rest * bend + share * unbend) + share * rest * (unbend - bend)
    return np.hstack([places, speeds / span])
