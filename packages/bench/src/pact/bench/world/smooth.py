"""Values between known ones: polynomials over an image, and lines and curves through tables."""

import math
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
from numpy.typing import NDArray

DEGREE = 3
AROUND = 4
POWERS = [powers for powers in product(range(DEGREE + 1), repeat=3) if sum(powers) <= DEGREE]


type Values = NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Smooth:
    """Several values as polynomials of row, column and height, up to the third degree.

    Attributes:
        factors: One row for each product of powers in `POWERS`, and one column for each value.
        middle: The place from which row, column and height count.
        reach: Where each of them counts as 1. This keeps the numbers small enough for 32 bits.
    """

    factors: NDArray[np.float32]
    middle: NDArray[np.float32]
    reach: NDArray[np.float32]

    def at(self, places: NDArray[np.float32]) -> NDArray[np.float32]:
        """Compute the values anywhere between the known places. Beyond them, they soon go astray.

        Args:
            places: Row, column and height, in the last of two axes.

        Returns:
            One row for each place, and one column for each value.
        """
        return _products((places - self.middle) / self.reach).astype(np.float32) @ self.factors


def _products(places: NDArray[Any]) -> NDArray[Any]:
    """Multiply the powers of row, column and height as `POWERS` lists them."""
    powers = [np.ones_like(places), places, places * places, places * places * places]
    return np.stack(
        [
            powers[row][:, 0] * powers[column][:, 1] * powers[height][:, 2]
            for row, column, height in POWERS
        ],
        axis=-1,
    )


def smoothed(places: NDArray[np.float64], values: NDArray[np.float64]) -> Smooth:
    """Draw polynomials as close as possible to known values.

    Args:
        places: Row, column and height of each known place. Each of the three has to take at least
            four different values, in all combinations.
        values: One row for each place, and one column for each value.

    Returns:
        What is exact if the values are polynomials of the third degree themselves.
    """
    lowest, highest = places.min(axis=0), places.max(axis=0)
    middle, reach = (highest + lowest) / 2, (highest - lowest) / 2
    factors = np.linalg.lstsq(_products((places - middle) / reach), values)[0]
    return Smooth(
        factors=factors.astype(np.float32),
        middle=middle.astype(np.float32),
        reach=reach.astype(np.float32),
    )


def _between(nodes: Values, wanted: Values) -> tuple[NDArray[np.int64], Values]:
    """Find the node below each wanted value, and how far it is to the next. The ends hold on."""
    first = np.clip(np.searchsorted(nodes, wanted, side="right") - 1, 0, len(nodes) - 2)
    share = (wanted - nodes[first]) / (nodes[first + 1] - nodes[first])
    return first, np.clip(share, 0, 1)


def blended(table: Values, axes: tuple[Values, ...], wanted: tuple[Values, ...]) -> Values:
    """Read a table between its nodes, on straight lines.

    Args:
        table: Its last axes are `axes`.
        axes: The nodes of each, rising.
        wanted: Where to read, for each of `axes`. All fit one shape. Beyond the first and the last
            node, the value there holds on.

    Returns:
        The axes of `table` before `axes`, and then the shape of `wanted`.
    """
    shape = np.broadcast_shapes(*map(np.shape, wanted))
    blended = np.zeros((*table.shape[: table.ndim - len(axes)], *shape))
    sides = [((1 - share, at), (share, at + 1)) for at, share in map(_between, axes, wanted)]
    for corner in product(*sides):
        weight = math.prod(share for share, _ in corner)
        blended += table[(..., *(at for _, at in corner))] * weight
    return blended


def curved(table: Values, axis: Values, wanted: Values) -> Values:
    """Read a table between its nodes, on curves of the third degree through the four nearest ones.

    Args:
        table: Its last two axes are `axis` and the points.
        axis: At least four nodes, rising.
        wanted: Where to read, one for each point. Beyond the ends, the value there holds on.

    Returns:
        The axes of `table` without `axis`.
    """
    at = np.clip(wanted, axis[0], axis[-1])
    first = np.clip(np.searchsorted(axis, at) - AROUND // 2, 0, len(axis) - AROUND)
    nodes = [axis[first + one] for one in range(AROUND)]
    found = np.zeros((*table.shape[:-2], len(at)))
    for one, node in enumerate(nodes):
        others = [other for other in range(AROUND) if other != one]
        weight = math.prod((at - nodes[other]) / (node - nodes[other]) for other in others)
        found += weight * table[..., first + one, np.arange(len(at))]
    return found
