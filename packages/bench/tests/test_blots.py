"""Tests of bell curves on a plane, against the formula for one curve and one point at a time."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.world.blots import REACH, Blots, heights_of, merged, together

type Values = NDArray[np.float64]


def drawn(seed: int, many: int, wide: float = 10) -> Blots:
    """Scatter curves of every shape over a square of 100 by 100."""
    chance = np.random.default_rng(seed)
    sides = chance.uniform(0.3, wide, size=(many, 2))
    tilt = chance.uniform(-0.9, 0.9, size=many) * sides.prod(axis=1)
    shapes = np.stack(
        [np.stack([sides[:, 0] ** 2, tilt], -1), np.stack([tilt, sides[:, 1] ** 2], -1)], -2
    )
    return Blots(
        centers=chance.uniform(0, 100, size=(many, 2)),
        shapes=shapes,
        amounts=chance.uniform(0, 5, size=(many, 3)),
    )


def by_hand(blots: Blots, points: Values) -> Values:
    """Add up the curves with the formula of the bell curve, without an end."""
    away = points[:, None] - blots.centers
    bent = np.einsum("pni,nij,pnj->pn", away, np.linalg.inv(blots.shapes), away)
    highest = blots.amounts / (2 * np.pi * np.sqrt(np.linalg.det(blots.shapes)))[:, None]
    total: Values = np.exp(-bent / 2) @ highest
    return total


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 10_000), st.integers(1, 60), st.sampled_from([1, 7, 400, 3000]))
def test_curves_add_up(seed: int, many: int, points: int) -> None:
    """Every curve ends at 4 standard deviations, where less than 0.04% of its height is left."""
    blots = drawn(seed, many)
    places = np.random.default_rng(seed).uniform(-20, 120, size=(points, 2))
    exact, found = by_hand(blots, places), heights_of(blots, places)
    highest = blots.amounts.max() / (2 * np.pi * np.sqrt(np.linalg.det(blots.shapes)))
    left_out = math.exp(-(REACH**2) / 2) * highest.sum()
    assert (np.abs(found - exact) <= left_out + 0.01 * exact + 1e-9).all()
    assert found.shape == (points, 3)


@settings(max_examples=20, deadline=None)
@given(st.integers(0, 10_000), st.floats(0.5, 6), st.floats(0.5, 6), st.floats(-0.8, 0.8))
def test_a_curve_adds_up_to_its_amount(seed: int, down: float, across: float, tilt: float) -> None:
    """Summed over a fine grid. Beyond its reach it is exactly nothing."""
    both = tilt * down * across
    amounts = np.random.default_rng(seed).uniform(1, 9, size=(1, 2))
    blot = Blots(
        centers=np.array([[30.2, 41.7]]),
        shapes=np.array([[[down**2, both], [both, across**2]]]),
        amounts=amounts,
    )
    grid = np.stack(np.meshgrid(np.arange(0, 80, 0.25), np.arange(0, 80, 0.25)), -1).reshape(-1, 2)
    found = heights_of(blot, grid)
    assert found.sum(axis=0) / 16 == pytest.approx(amounts[0], rel=0.005)
    beyond = np.array([[30.2 + 4.1 * down, 41.7], [30.2, 41.7 - 4.1 * across]])
    assert heights_of(blot, beyond).tolist() == [[0, 0], [0, 0]]
    near = np.array([[30.2 + 3.9 * down, 41.7], [30.2, 41.7 - 3.9 * across]])
    assert (heights_of(blot, near) > 0).all()


@settings(max_examples=30, deadline=None)
@given(st.integers(0, 10_000), st.integers(1, 30), st.integers(1, 8))
def test_merged_curves_hold_as_much_and_are_as_wide(seed: int, many: int, several: int) -> None:
    """Amount, middle and width of every group stay, and so does the sum seen from far away."""
    blots = drawn(seed, many)
    fewer = merged(blots, several)
    assert len(fewer.centers) == math.ceil(many / several)
    assert fewer.amounts.sum(axis=0) == pytest.approx(blots.amounts.sum(axis=0))
    for group in range(len(fewer.centers)):
        some = slice(group * several, (group + 1) * several)
        weights = blots.amounts[some].sum(axis=1)
        assert fewer.amounts[group] == pytest.approx(blots.amounts[some].sum(axis=0))
        middle = np.average(blots.centers[some], axis=0, weights=weights)
        assert fewer.centers[group] == pytest.approx(middle)
        away = blots.centers[some] - middle
        shapes = blots.shapes[some] + np.einsum("ni,nj->nij", away, away)
        assert fewer.shapes[group] == pytest.approx(np.average(shapes, axis=0, weights=weights))


@settings(max_examples=20, deadline=None)
@given(st.integers(0, 10_000), st.lists(st.integers(0, 20), min_size=1, max_size=4))
def test_plumes_add_up(seed: int, sizes: list[int]) -> None:
    """Curves of several plumes give the sum of each. No curve at all gives nothing."""
    plumes = [drawn(seed + one, many) for one, many in enumerate(sizes)]
    places = np.random.default_rng(seed).uniform(0, 100, size=(500, 2))
    each = np.sum([heights_of(plume, places) for plume in plumes], axis=0)
    assert heights_of(together(plumes), places) == pytest.approx(each, rel=0.01, abs=1e-4)
    assert heights_of(merged(drawn(seed, 0), 4), places).max() == 0
