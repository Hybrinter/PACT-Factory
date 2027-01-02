"""Tests of what plumes do to light, against the computation for one line of sight alone."""

from functools import cache

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.world.air import SkyAngles
from pact.bench.world.layers import Particles, layer_light, layer_tables
from pact.bench.world.veils import Veils, veils_over
from pact.common.contracts.images import Band

KINDS = tuple(Particles)
ROWS, COLUMNS = np.linspace(0, 1023, 5), np.linspace(0, 2047, 9)
BANDS = st.sampled_from(list(Band))

type Values = NDArray[np.float64]


def sky(zenith: float, view: float, azimuth: float, places: Values) -> SkyAngles:
    """Let the directions change over the image as they do over 60 km of ground."""
    down, across = places[:, 0] / 1023, places[:, 1] / 2047
    return SkyAngles(
        zeniths=zenith + 0.3 * down - 0.2 * across,
        views=view + 4 * down + 1.5 * across,
        azimuths=azimuth + 1.5 * down - 3 * across,
    )


@cache
def veils(band: Band, zenith: float, view: float, azimuth: float) -> Veils:
    """Work out the tables of one view."""
    nodes = np.stack(np.meshgrid(ROWS, COLUMNS, indexing="ij"), axis=-1).reshape(-1, 2)
    return veils_over(band, sky(zenith, view, azimuth, nodes), ROWS, COLUMNS)


VIEWS = st.tuples(
    BANDS, st.sampled_from([5.0, 40.0, 70.0]), st.sampled_from([0.0, 35.0, 60.0]), st.just(100.0)
)


@settings(max_examples=60, deadline=None)
@given(
    VIEWS,
    st.integers(0, 3),
    st.floats(0.001, 60),
    st.tuples(st.floats(0, 1023), st.floats(0, 2047)),
)
def test_tables_agree_with_each_line_of_sight(
    given_view: tuple[Band, float, float, float],
    kind: int,
    depth: float,
    pixel: tuple[float, float],
) -> None:
    """A line of sight crosses more of a layer than lies straight below it, and so does the Sun."""
    band, zenith, view, azimuth = given_view
    found, pixels = veils(*given_view), np.array([pixel])
    depths = np.zeros((1, 4), dtype=np.float32)
    depths[0, kind] = depth
    angles = sky(zenith, view, azimuth, pixels)
    table = layer_tables()[KINDS[kind]]
    seen = layer_light(table, band, angles, depth * np.cos(np.radians(angles.views)))
    sunny = layer_light(table, band, angles, depth * np.cos(np.radians(angles.zeniths)))
    for read, exact in (
        (found.read(found.reflections, pixels, depths), seen.reflections),
        (found.read(found.glows, pixels, depths), seen.totals - seen.directs),
        (found.read(found.returns, pixels, depths), seen.returns),
        (found.read(found.shades, pixels, depths), sunny.sun_totals - sunny.sun_directs),
        (found.straight(depths), seen.directs),
        (found.straight(depths), sunny.sun_directs),
    ):
        assert read == pytest.approx(exact, rel=0.02, abs=5e-4)


@settings(max_examples=30, deadline=None)
@given(VIEWS, st.tuples(*[st.floats(0, 8)] * 4))
def test_kinds_share_a_plume(
    given_view: tuple[Band, float, float, float], amounts: tuple[float, float, float, float]
) -> None:
    """Each counts by its share of the depth, and what goes straight through is a product."""
    found, pixels = veils(*given_view), np.array([[300.0, 900.0]])
    depths = np.array([amounts], dtype=np.float32)
    total = float(depths.sum())
    alone = np.diag(np.full(4, total, dtype=np.float32))
    for table in (found.reflections, found.glows, found.returns, found.shades):
        each = found.read(table, np.repeat(pixels, 4, axis=0), alone)
        mixed = found.read(table, pixels, depths)[0]
        if total > 0:
            assert mixed == pytest.approx(depths[0] @ each / total, rel=1e-4, abs=1e-9)
        else:
            assert mixed.max() == 0
    single = found.straight(np.diag(depths[0]))
    assert found.straight(depths)[0] == pytest.approx(single.prod(axis=0), rel=1e-5)


@settings(max_examples=20, deadline=None)
@given(VIEWS, st.integers(0, 3), st.floats(70, 1e4))
def test_the_deepest_plumes_look_alike(
    given_view: tuple[Band, float, float, float], kind: int, depth: float
) -> None:
    """The tables end at a depth of 64."""
    found = veils.__wrapped__(*given_view)
    depths = np.zeros((2, 4), dtype=np.float32)
    depths[:, kind] = 64, depth
    pixels = np.array([[10.0, 10.0]] * 2)
    first, second = found.read(found.reflections, pixels, depths)
    assert first == pytest.approx(second)
