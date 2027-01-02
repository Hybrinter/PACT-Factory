"""Tests of bell curves on a plane, against the formula for one curve and one point at a time."""

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.world.blots import REACH, Blots, heights_of, together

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


@settings(max_examples=20, deadline=None)
@given(st.integers(0, 10_000), st.lists(st.integers(0, 20), min_size=1, max_size=4))
def test_plumes_add_up(seed: int, sizes: list[int]) -> None:
    """Curves of several plumes give the sum of each. No curve at all gives nothing."""
    plumes = [drawn(seed + one, many) for one, many in enumerate(sizes)]
    places = np.random.default_rng(seed).uniform(0, 100, size=(500, 2))
    each = np.sum([heights_of(plume, places) for plume in plumes], axis=0)
    assert np.allclose(heights_of(together(plumes), places), each, rtol=0.01, atol=1e-4)
    assert heights_of(drawn(seed, 0), places).max() == 0


@settings(max_examples=20, deadline=None)
@given(st.integers(0, 10_000), st.integers(1, 20))
def test_curves_out_of_reach_do_not_count(seed: int, many: int) -> None:
    """A point between two groups has exactly the sum of the nearer one."""
    near = drawn(seed, many)
    away = Blots(centers=near.centers + 145, shapes=near.shapes, amounts=near.amounts * 1e9)
    point = np.array([[50.0, 50]])
    there = point - away.centers
    some = (np.abs(there) > REACH * np.sqrt(np.diagonal(near.shapes, 0, 1, 2))).any(axis=1)
    beyond = Blots(centers=away.centers[some], shapes=away.shapes[some], amounts=away.amounts[some])
    found = heights_of(together([near, beyond]), point)
    assert np.array_equal(found, heights_of(near, point))


def test_tiles_group_points_into_small_squares() -> None:
    """Fast deterministic check of tiling boundaries so bad tile splits fail immediately."""
    size = np.array([100, 100])
    grid = np.stack(np.meshgrid(*map(np.arange, size), indexing="ij"), -1).reshape(-1, 2)
    points = np.random.default_rng(0).permutation(grid.astype(np.float64))
    centers = np.array([(50.3, 50.7), (0.0, 0.0), size - 1.0])
    amounts = np.array([[1e20, 0], [0, 1], [0, 1]])
    blots = Blots(centers=centers, shapes=np.tile(4.0 * np.eye(2), (3, 1, 1)), amounts=amounts)
    shown = heights_of(blots, points)[:, 0] > 0
    farthest = float(np.abs(points[shown] - centers[0]).max())
    assert REACH * 2 + 2 < farthest < REACH * 2 + 26
    offset = np.array([1000.0, 1000.0])
    line = np.column_stack([np.full(2000, offset[0]), offset[1] + np.linspace(0, 1000, 2000)])
    line_centers = np.array(
        [(offset[0], offset[1] + 500.0), offset, offset + np.array([0.0, 1000.0])]
    )
    line_blots = Blots(
        centers=line_centers, shapes=np.tile(4.0 * np.eye(2), (3, 1, 1)), amounts=amounts
    )
    line_shown = heights_of(line_blots, line)[:, 0] > 0
    line_farthest = float(np.abs(line[line_shown] - line_centers[0]).max())
    assert REACH * 2 + 2 < line_farthest < REACH * 2 + 20


@settings(max_examples=12, deadline=None)
@given(
    st.tuples(st.floats(45, 155), st.floats(45, 75)),
    st.floats(1.5, 2.2),
    st.tuples(st.integers(-5000, 5000), st.integers(-5000, 5000)),
    st.integers(0, 10_000),
)
def test_points_are_computed_in_small_squares(
    middle: tuple[float, float], width: float, corner: tuple[int, int], seed: int
) -> None:
    """A curve ends at the edge of the square that it reaches into, and not before or far beyond.

    One by one, points would take far too long, and so would all of them for each curve. Two more
    curves in the corners make the whole image count.
    """
    size = np.array([200, 120])
    grid = np.stack(np.meshgrid(*map(np.arange, size), indexing="ij"), -1).reshape(-1, 2)
    points = (grid + np.array(corner)).astype(np.float64)
    points = np.random.default_rng(seed).permutation(points)
    centers = np.array([middle, (0.0, 0.0), size - 1.0]) + np.array(corner)
    amounts = np.array([[1e20, 0], [0, 1], [0, 1]])
    blots = Blots(centers=centers, shapes=np.tile(width**2 * np.eye(2), (3, 1, 1)), amounts=amounts)
    shown = heights_of(blots, points)[:, 0] > 0
    farthest = float(np.abs(points[shown] - centers[0]).max())
    assert REACH * width + 2 < farthest < REACH * width + 26
