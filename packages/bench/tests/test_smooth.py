"""Tests of values between known ones, against polynomials."""

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.bench.world.smooth import POWERS, blended, curved, smoothed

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


@given(
    st.lists(st.floats(-5, 5), min_size=8, max_size=8),
    st.lists(st.tuples(st.floats(-3, 9), st.floats(0, 5)), min_size=1, max_size=5),
)
def test_straight_lines_are_read_exactly(
    factors: list[float], asked: list[tuple[float, float]]
) -> None:
    """A table holds the last value beyond its ends, and two values do not disturb each other."""
    rows, columns = np.array([-1.0, 0, 2, 7]), np.array([0.0, 1, 5])

    def values(row: np.ndarray, column: np.ndarray) -> np.ndarray:
        terms = np.stack(
            [np.ones_like(row * column), row + 0 * column, column + 0 * row, row * column]
        )
        return np.tensordot(np.reshape(factors, (2, 4)), terms, axes=1)

    table = values(rows[:, None], columns[None])
    at = np.array(asked).T
    held = np.clip(at[0], -1, 7)
    assert blended(table, (rows, columns), (at[0], at[1])) == pytest.approx(
        values(held, at[1]), abs=1e-9
    )
    square = blended(table, (rows, columns), (at[0][:, None], at[1]))
    assert square == pytest.approx(values(held[:, None], at[1]), abs=1e-9)


@given(
    st.lists(st.floats(-5, 5), min_size=4, max_size=4),
    st.lists(st.floats(-2, 9), min_size=1, max_size=6),
)
def test_curves_of_the_third_degree_are_read_exactly(
    factors: list[float], asked: list[float]
) -> None:
    """Each point may have a curve of its own."""
    axis, wanted = np.array([-1.0, 0, 1, 2.5, 4, 7]), np.array(asked)
    own = np.arange(len(wanted))
    table = np.polynomial.polynomial.polyval(axis, factors)[:, None] + own
    held = np.polynomial.polynomial.polyval(np.clip(wanted, -1, 7), factors) + own
    found = curved(np.stack([table, 2 * table]).astype(np.float64), axis, wanted)
    assert found == pytest.approx(np.stack([held, 2 * held]), abs=1e-7)
