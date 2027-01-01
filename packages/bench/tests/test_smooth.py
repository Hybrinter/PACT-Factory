"""Tests of smooth values, against polynomials that are known."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.bench.world.smooth import POWERS, smoothed

FACTORS = st.lists(st.floats(-5, 5), min_size=20, max_size=20)
CORNERS = st.tuples(st.floats(-50, 50), st.floats(0, 900), st.floats(0, 4000))
SIDES = st.tuples(st.floats(10, 2000), st.floats(10, 2000), st.floats(100, 4000))


@given(
    FACTORS, CORNERS, SIDES, st.lists(st.tuples(*[st.floats(-1, 1)] * 3), min_size=1, max_size=5)
)
def test_polynomials_of_the_third_degree_come_back(
    factors: list[float],
    corner: tuple[float, float, float],
    sides: tuple[float, float, float],
    asked: list[tuple[float, float, float]],
) -> None:
    """Every product of powers keeps its own factor, and two values do not disturb each other."""
    assert len(set(POWERS)) == 20
    assert max(map(sum, POWERS)) == 3
    steps = np.linspace(-1, 1, 5)
    known = np.stack([one.ravel() for one in np.meshgrid(steps, steps, steps)], axis=-1)

    def values(places: np.ndarray) -> np.ndarray:
        terms = [
            factor * np.prod(places ** np.array(powers), axis=1)
            for factor, powers in zip(factors, POWERS, strict=True)
        ]
        return np.stack([np.sum(terms, axis=0), 1 - 2 * places[:, 2]], axis=-1)

    middle, reach = np.array(corner) + np.array(sides) / 2, np.array(sides) / 2
    smooth = smoothed(middle + reach * known, values(known))
    assert smooth.factors[:, 0] == pytest.approx(factors, abs=1e-4)
    assert smooth.middle == pytest.approx(middle, rel=1e-5, abs=1e-4)
    places = np.array(asked)
    found = smooth.at((middle + reach * places).astype(np.float32))
    assert found.dtype == np.float32
    assert found == pytest.approx(values(places), abs=0.02)
