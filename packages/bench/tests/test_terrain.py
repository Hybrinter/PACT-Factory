"""Tests of lines that fall onto terrain, against planes, a ridge by hand and tiny steps."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.world.terrain import (
    FallingLines,
    Terrain,
    UnpreparedGroundError,
    between_points,
    first_hits,
    heights_on,
    meeting_layer,
    places_on,
    read_grid,
    read_terrain,
    steepest_rise,
)
from pact.common.contracts.units import Degrees, Meters

SHARES = st.floats(0, 1)
SLOPES = st.floats(-4, 4)


def terrain(heights: NDArray[np.float64]) -> Terrain:
    """Put heights on a grid of 90 m or so."""
    return Terrain(
        south=Degrees(10),
        west=Degrees(20),
        row_spacing=Degrees(1 / 1200),
        column_spacing=Degrees(1 / 1200),
        heights=np.ascontiguousarray(heights, dtype=np.float32),
    )


def straight(
    top: float, rows: NDArray[np.float64], columns: NDArray[np.float64], bottom: float = 0
) -> FallingLines:
    """Make lines between two heights, given where they are at the bottom and at the top."""
    return FallingLines(
        top=Meters(top),
        bottom=Meters(bottom),
        rows=np.stack([rows[0], rows.mean(axis=0), rows[1]]),
        columns=np.stack([columns[0], columns.mean(axis=0), columns[1]]),
    )


@pytest.mark.parametrize(
    ("shape", "spacing", "order"), [((1, 5), 1.0, "C"), ((5, 5), 0.0, "C"), ((5, 4), 1.0, "F")]
)
def test_a_grid_without_area_or_order_is_refused(
    shape: tuple[int, int], spacing: float, order: str
) -> None:
    """One row has no area, points on top of each other neither, and columns first are slow."""
    heights = np.zeros(shape, dtype=np.float32)
    with pytest.raises(ValueError, match=r"no terrain|row after row"):
        Terrain(
            south=Degrees(0),
            west=Degrees(0),
            row_spacing=Degrees(1),
            column_spacing=Degrees(spacing),
            heights=heights if order == "C" else np.asfortranarray(heights),
        )


@given(SHARES, SHARES, SLOPES, SLOPES)
def test_a_plane_is_read_exactly(down: float, across: float, steep: float, tilt: float) -> None:
    """Between its points, the ground changes evenly in both directions."""
    rows, columns = np.mgrid[0:7, 0:9]
    plane = terrain(100 + steep * rows + tilt * columns)
    found = heights_on(plane, np.array([down * 6]), np.array([across * 8]))
    assert found[0] == pytest.approx(100 + steep * down * 6 + tilt * across * 8, abs=1e-4)


@pytest.mark.parametrize(("row", "column"), [(-0.1, 1), (3.1, 1), (1, -0.1), (1, 4.1)])
def test_outside_the_grid_nothing_is_known(row: float, column: float) -> None:
    """No height is made up."""
    with pytest.raises(UnpreparedGroundError, match="leave"):
        heights_on(terrain(np.zeros((4, 5))), np.array([row]), np.array([column]))


@given(st.integers(0, 999), st.lists(st.tuples(SHARES, SHARES), min_size=1, max_size=5))
def test_every_value_is_read_like_a_height(seed: int, shares: list[tuple[float, float]]) -> None:
    """Points outside the grid are refused in the same way."""
    grid = np.random.default_rng(seed).uniform(-9, 9, (4, 6, 3))
    rows, columns = (np.array(shares) * (3, 5)).T.astype(np.float32)
    found = between_points(grid, rows, columns)
    for value in range(3):
        alone = heights_on(
            terrain(grid[..., value]), rows.astype(np.float64), columns.astype(np.float64)
        )
        assert found[:, value] == pytest.approx(alone, abs=1e-4)
    with pytest.raises(UnpreparedGroundError, match="1 lines"):
        between_points(grid, np.append(rows, np.float32(3.1)), np.append(columns, np.float32(0)))


@given(st.integers(2, 5), st.integers(2, 5), st.integers(1, 4))
def test_a_file_has_to_fill_its_grid(rows: int, columns: int, layers: int) -> None:
    """Each layer has as many rows as the file says."""
    numbers = np.arange(layers * rows * columns).reshape(-1, columns)
    head = "south,west,row_spacing,column_spacing,rows"
    lines = [head, f"1,2,3,4,{rows}", *(",".join(map(str, row)) for row in numbers.tolist())]
    names, found = read_grid("\n".join(lines))
    assert names == {"south": 1, "west": 2, "row_spacing": 3, "column_spacing": 4, "rows": rows}
    assert found.tolist() == numbers.reshape(layers, rows, columns).tolist()
    land = read_terrain("\n".join(lines))
    assert land.heights.tolist() == found[0].tolist()
    assert [float(one) for one in (land.south, land.west, *land.spacings)] == [1, 2, 3, 4]
    for damaged in ([*lines[:-1], "1"], lines[:-1], [f"{head},zenith", *lines[1:]]):
        with pytest.raises(ValueError, match=r"reshape|inhomogeneous|zip"):
            read_terrain("\n".join(damaged))


@given(SHARES, SLOPES, SLOPES, SLOPES)
def test_a_line_bends_as_a_curve_of_second_degree(
    share: float, start: float, slope: float, bend: float
) -> None:
    """Any such curve is known from three of its places."""
    places = np.array([start + slope * x + bend * x * x for x in (0, 0.5, 1)])
    found = float(places_on(places, np.array(share)))
    assert found == pytest.approx(start + slope * share + bend * share * share, abs=1e-9)


@settings(max_examples=40)
@given(st.floats(0, 60), SLOPES, SLOPES, st.floats(-12, 12), st.floats(-12, 12))
def test_lines_end_on_a_tilted_plane(
    height: float, steep: float, tilt: float, north: float, east: float
) -> None:
    """The height of the line and that of the ground are then the same, for any even slope."""
    rows, columns = np.mgrid[0:60, 0:60]
    plane = terrain(200 + height + steep * (rows - 30) + tilt * (columns - 30))
    lines = straight(
        500,
        np.array([[30.0, 25.0], [30.0 + north, 25.0 + north]]),
        np.array([[30.0, 33.0], [30.0 + east, 33.0 + east]]),
    )
    share = first_hits(plane, lines)
    fall = 500 - steep * north - tilt * east
    start = 200 + height + np.array([0, -5 * steep + 3 * tilt])
    assert share == pytest.approx(start / fall, abs=1e-3)


@given(st.floats(60, 590), st.floats(0, 9), st.floats(0, 9))
def test_only_the_ground_below_the_lines_decides_where_they_can_end(
    height: float, north: float, east: float
) -> None:
    """A mountain and a valley beside them change nothing, and one below them does."""
    heights = np.full((30, 30), height)
    heights[25, 5], heights[5, 25] = 600, 50
    lines = straight(
        600,
        np.array([[5.0, 6.0], [5.0 + north, 6.0]]),
        np.array([[5.0, 5.0], [5.0, 5.0 + east]]),
        bottom=50,
    )
    low, high = meeting_layer(terrain(heights), lines)
    assert low < (height - 50) / 550 < high
    assert high - low == pytest.approx(2e-6, abs=3e-7)
    heights[6, 5] = 595
    assert meeting_layer(terrain(heights), lines)[1] == pytest.approx(545 / 550, abs=2e-6)


@given(SLOPES, SLOPES, st.floats(-9, 9), st.floats(-9, 9), st.floats(0.1, 0.5))
def test_the_rise_below_lines_on_a_plane_is_known(
    steep: float, tilt: float, north: float, east: float, low: float
) -> None:
    """It is the slope times the way along it, for the line that moves furthest."""
    rows, columns = np.mgrid[0:40, 0:40]
    plane = terrain(200 + steep * rows + tilt * columns)
    lines = straight(
        550,
        np.array([[20.0, 20.0], [20.0 + north, 20.0]]),
        np.array([[20.0, 20.0], [20.0, 20.0 + east]]),
        bottom=50,
    )
    by_hand = (abs(steep * north) + abs(tilt * east)) / 500
    assert steepest_rise(plane, lines, low, low + 0.4) == pytest.approx(by_hand, abs=1e-5)


def test_lines_may_reach_the_very_edge() -> None:
    """The last row and column still have a height."""
    lines = straight(500, np.array([[0.0, 8.0]] * 2), np.array([[8.0, 0.0]] * 2))
    assert first_hits(terrain(np.full((9, 9), 250.0)), lines) == pytest.approx(0.5)


@pytest.mark.parametrize("reach", [2.0, 4.0])
def test_a_ridge_hides_what_lies_behind_it(reach: float) -> None:
    """One ridge is 300 m high and falls to 0 within one cell on each side, at column 20.

    A line that reaches `reach` cells to the east per 300 m of height meets its western side, its
    eastern side or the plain behind, all worked out by hand.
    """
    heights = np.zeros((9, 60))
    heights[:, 20] = 300
    ends = np.array([10.0, 20.5, 19.5, 20.5 - reach, 25.0])
    lines = straight(600, np.full((2, 5), 4.0), np.stack([ends, ends + 2 * reach]))
    share = first_hits(terrain(heights), lines)
    on_east_side = (21 - ends) / (reach + 1) * 300
    top_passed = ends + reach * 1.0
    by_hand = np.where(
        (ends < 21) & (top_passed > 20), on_east_side, np.where(ends >= 21, 0, np.nan)
    )
    is_plain = (ends < 19) & (top_passed < 20)
    by_hand = np.where(is_plain, 0, by_hand)
    assert np.isfinite(by_hand).sum() >= 4
    known = np.isfinite(by_hand)
    assert share[known] * 600 == pytest.approx(by_hand[known], abs=3)


@settings(max_examples=25, deadline=None)
@given(
    st.integers(0, 10_000), st.floats(-6, 6), st.sampled_from([(1, 0), (0, 1)]), st.floats(20, 400)
)
def test_steep_ground_is_met_where_tiny_steps_meet_it(
    seed: int, reach: float, direction: tuple[int, int], relief: float
) -> None:
    """Lines along rows or columns end on the ground, and never later than tiny steps would."""
    rng = np.random.default_rng(seed)
    ground = terrain(50 + rng.uniform(1, relief, (30, 30)))
    north, east = reach * direction[0], reach * direction[1]
    start = rng.uniform(10, 20, (2, 50))
    lines = straight(
        450,
        np.stack([start[0], start[0] + north]),
        np.stack([start[1], start[1] + east]),
        bottom=50,
    )
    shares = np.linspace(1, 0, 1001)[:, None]
    above = (
        50 + 400 * shares - heights_on(ground, start[0] + north * shares, start[1] + east * shares)
    )
    slow = shares[np.argmax(above <= 0, axis=0), 0]
    share = first_hits(ground, lines)
    met = heights_on(ground, start[0] + north * share, start[1] + east * share)
    assert met == pytest.approx(50 + 400 * share, abs=0.5)
    assert (share >= slow - 1e-3).all()


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10_000), st.floats(-6, 6), st.floats(-6, 6), st.floats(20, 400))
def test_lines_in_any_direction_end_on_the_ground(
    seed: int, north: float, east: float, relief: float
) -> None:
    """Also those that cross the cells at an angle."""
    rng = np.random.default_rng(seed)
    ground = terrain(50 + rng.uniform(1, relief, (30, 30)))
    start = rng.uniform(10, 20, (2, 50))
    lines = straight(
        450,
        np.stack([start[0], start[0] + north]),
        np.stack([start[1], start[1] + east]),
        bottom=50,
    )
    share = first_hits(ground, lines)
    met = heights_on(ground, start[0] + north * share, start[1] + east * share)
    assert met == pytest.approx(50 + 400 * share, abs=0.05 * relief)


def test_lines_that_leave_the_terrain_are_refused() -> None:
    """Otherwise an image would show ground that nobody prepared."""
    lines = straight(500, np.array([[3.0], [3.0]]), np.array([[3.0], [30.0]]))
    flat = terrain(np.zeros((9, 9)))
    with pytest.raises(UnpreparedGroundError, match="of 9 cells"):
        meeting_layer(flat, lines)
    with pytest.raises(UnpreparedGroundError, match="of 9 cells"):
        steepest_rise(flat, lines, 0, 1)
    with pytest.raises(UnpreparedGroundError, match="of 9 cells"):
        first_hits(flat, lines)
