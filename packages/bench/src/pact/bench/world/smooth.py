"""Polynomials that stand for values which change smoothly over an image."""

from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
from numpy.typing import NDArray

DEGREE = 3
POWERS = [powers for powers in product(range(DEGREE + 1), repeat=3) if sum(powers) <= DEGREE]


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
