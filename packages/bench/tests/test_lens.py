"""Tests of blur and smear, against sums over a fine grid."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.world.lens import spread, spread_of
from pact.common.contracts.units import Pixels

type Values = NDArray[np.float64]

BLURS = st.floats(0.45, 1.5)
MOVES = st.tuples(st.floats(-4, 4), st.floats(-4, 4))


def shares(blur: float, smear: tuple[float, float]) -> Values:
    return spread_of(Pixels(blur), (Pixels(smear[0]), Pixels(smear[1])))


def places(found: Values) -> tuple[Values, Values]:
    """List how far each share lies below and to the right of the middle."""
    down, across = (np.arange(size) - size // 2 for size in found.shape)
    below, beside = np.meshgrid(down.astype(float), across.astype(float), indexing="ij")
    return below, beside


@settings(deadline=None)
@given(BLURS, MOVES)
def test_light_spreads_as_far_as_lens_and_movement_tell(
    blur: float, smear: tuple[float, float]
) -> None:
    """Spot, square pixel and movement each add to the variance. Only the movement is slanted."""
    found = shares(blur, smear)
    down, across = places(found)
    assert found.sum() == pytest.approx(1)
    assert found.min() >= 0
    assert (found * down).sum() == pytest.approx(0, abs=1e-9)
    assert (found * across).sum() == pytest.approx(0, abs=1e-9)
    still = blur**2 + 1 / 12
    for axis, move in ((down, smear[0]), (across, smear[1])):
        assert (found * axis**2).sum() == pytest.approx(still + move**2 / 12, rel=0.02, abs=0.03)
    assert (found * down * across).sum() == pytest.approx(
        smear[0] * smear[1] / 12, rel=0.02, abs=0.03
    )


@settings(max_examples=25, deadline=None)
@given(BLURS, MOVES, st.integers(0, 1000))
def test_every_pixel_gathers_from_around_it(
    blur: float, smear: tuple[float, float], seed: int
) -> None:
    """Summed by hand for single pixels, also at the edge, where the last pixel goes on."""
    chance = np.random.default_rng(seed)
    light = chance.uniform(1, 9, size=(23, 31, 2)).astype(np.float32)
    weights = shares(blur, smear)
    found = spread(light, weights)
    down, across = (one.astype(int) for one in places(weights))
    for row, column in ((11, 15), (0, 0), (22, 3), (7, 30)):
        around = light[np.clip(row - down, 0, 22), np.clip(column - across, 0, 30)]
        by_hand = np.einsum("ij,ijb->b", weights, around)
        assert found[row, column] == pytest.approx(by_hand, rel=2e-3)
    assert found.shape == light.shape


@settings(max_examples=25, deadline=None)
@given(BLURS, st.tuples(st.floats(-2, 2), st.floats(-2, 2)), st.floats(1, 3))
def test_a_bright_spot_is_as_if_sampled_finely(
    blur: float, smear: tuple[float, float], width: float
) -> None:
    """One sample in every pixel is within 4.5% for a spot that is about as wide as one."""
    rows, columns = np.mgrid[:31, :31].astype(np.float32)
    spot = np.exp(-((rows - 15.3) ** 2 + (columns - 14.8) ** 2) / (2 * width**2))
    found = spread(spot[..., None], shares(blur, smear))[..., 0]
    parts = (np.arange(8) + 0.5) / 8 - 0.5
    steps = (np.arange(24) + 0.5) / 24 - 0.5
    exact = np.zeros((31, 31))
    wide = width**2 + blur**2
    for step in steps:
        sides = [
            np.exp(-((axis[:, None] + parts - middle - step * move) ** 2) / (2 * wide)).mean(axis=1)
            for axis, middle, move in (
                (rows[:, 0], 15.3, smear[0]),
                (columns[0], 14.8, smear[1]),
            )
        ]
        exact += np.outer(*sides) * width**2 / wide / len(steps)
    assert found == pytest.approx(exact, abs=0.045 * exact.max())
    assert math.isclose(found.sum(), 2 * math.pi * width**2, rel_tol=0.02)
