"""Tests of how ground and water reflect, against limits that are known by hand."""

import math

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.world.air import SkyAngles
from pact.bench.world.ground import (
    ISOTROPIC,
    LEAVES,
    SHADOWS,
    Ground,
    glare,
    glitter,
    narrow_shares,
    read_ground,
    surroundings,
)
from pact.common.contracts.images import Band
from pact.common.contracts.units import Degrees, MetersPerSecond

GREEN = 1


def angles(zenith: float, view: float, azimuth: float) -> SkyAngles:
    """Look from one direction."""
    return SkyAngles(
        zeniths=np.array([zenith]), views=np.array([view]), azimuths=np.array([azimuth])
    )


def mixed(leaves: float, shadows: float) -> NDArray[np.float64]:
    """Mix the kernels. Both are 0 if Sun and station stand overhead. No land is darker than 0."""
    share: NDArray[np.float64] = (ISOTROPIC + leaves * LEAVES + shadows * SHADOWS) / ISOTROPIC
    return np.maximum(share, 0)


@given(st.floats(0, 80))
def test_land_is_brightest_with_the_sun_in_the_back(zenith: float) -> None:
    """There, one sees no shadows, and both kernels have a short form."""
    sun = math.radians(zenith)
    leaves = math.pi / 4 / math.cos(sun) - math.pi / 4
    shadows = 1 / math.cos(sun) ** 2 - 1 / math.cos(sun)
    found = glare(angles(zenith, zenith, 180), Degrees(0))[0]
    assert found == pytest.approx(mixed(leaves, shadows), rel=1e-6)


@given(st.floats(35, 80), st.floats(35, 80))
def test_shadows_do_not_overlap_far_from_the_sun(zenith: float, view: float) -> None:
    """Looking towards a low Sun, one sees the dark side of every crown."""
    sun, eye = math.radians(zenith), math.radians(view)
    slants = 1 / math.cos(sun) + 1 / math.cos(eye)
    between = math.cos(sun + eye)
    shadows = (1 + between) / 2 / math.cos(sun) / math.cos(eye) - slants
    bent = (math.pi / 2 - sun - eye) * between + math.sin(sun + eye)
    leaves = bent / (math.cos(sun) + math.cos(eye)) - math.pi / 4
    found = glare(angles(zenith, view, 0), Degrees(0))[0]
    assert found == pytest.approx(mixed(leaves, shadows), rel=1e-6)


@given(st.floats(0, 80), st.floats(0, 80), st.floats(0, 180), st.floats(0, 80))
def test_sun_and_station_can_change_places(
    zenith: float, view: float, azimuth: float, seen: float
) -> None:
    """Light takes the same way back. From where the photograph was taken, nothing changes."""
    one, other = angles(zenith, view, azimuth), angles(view, zenith, azimuth)
    assert glare(one, Degrees(seen)) == pytest.approx(glare(other, Degrees(seen)))
    assert glare(angles(seen, 0, azimuth), Degrees(seen)) == pytest.approx(1)
    photographed = glare(angles(seen, 0, 0), Degrees(0))
    assert glare(one, Degrees(seen)) * photographed == pytest.approx(glare(one, Degrees(0)))


@given(st.floats(5, 50), st.floats(0, 12), st.floats(5, 30), st.floats(-20, 20))
def test_water_glitters_most_like_a_mirror(
    zenith: float, wind: float, away: float, aside: float
) -> None:
    """Away from the mirrored Sun, fewer waves have the right tilt. Wind makes them more."""
    calm, windy = MetersPerSecond(wind), MetersPerSecond(wind + 3)
    mirror = angles(zenith, zenith, 0)
    off = angles(zenith, zenith, min(180, abs(aside) + away * 3))
    assert glitter(off, calm) < glitter(mirror, calm)
    assert glitter(mirror, windy) < glitter(mirror, calm)


@given(st.floats(0, 35), st.floats(0, 5))
def test_water_reflects_as_much_as_fresnel_says(zenith: float, wind: float) -> None:
    """In all directions together, waves reflect about as much as a mirror of water."""
    edges = np.radians(np.linspace(0, 85, 171))
    views, turns = np.meshgrid((edges[1:] + edges[:-1]) / 2, np.radians(np.arange(0.5, 180)))
    sky = SkyAngles(
        zeniths=np.full(views.size, zenith),
        views=np.degrees(views.ravel()),
        azimuths=np.degrees(turns.ravel()),
    )
    solid = 2 * np.sin(views.ravel()) * np.diff(edges)[0] * np.radians(1)
    total = np.sum(glitter(sky, MetersPerSecond(wind)) / np.pi * np.cos(views.ravel()) * solid)
    inside = math.asin(math.sin(math.radians(zenith)) / 1.33)
    straight, bent = math.cos(math.radians(zenith)), math.cos(inside)
    across = (straight - 1.33 * bent) / (straight + 1.33 * bent)
    along = (1.33 * straight - bent) / (1.33 * straight + bent)
    assert total == pytest.approx((across**2 + along**2) / 2, rel=0.1)


@given(st.floats(0, 1), st.floats(-1, 1))
def test_infrared_bands_lie_on_a_line_between_the_measured_ones(level: float, rise: float) -> None:
    """Each band takes the value of the line in its middle. Colors are measured directly."""
    line = [
        level + rise * (wave - 865) / 745 for wave in (865, 940, 1040, 1130, 1245, 1415, 1600, 1610)
    ]
    shares = np.array([[0.1, 0.2, 0.3, line[0], line[-1], 7]], dtype=np.float32)
    assert narrow_shares(shares, Band.SWIR)[0] == pytest.approx(line[1:-1], abs=1e-6)
    assert narrow_shares(shares, Band.VISIBLE).tolist() == shares[:, :3].tolist()


@given(
    st.tuples(st.integers(3, 70), st.integers(3, 70)),
    st.floats(0.0002, 0.006),
    st.floats(0.0003, 0.009),
    st.integers(0, 999),
)
def test_surroundings_are_means_of_blocks(
    size: tuple[int, int], down: float, across: float, seed: int
) -> None:
    """Blocks are about 500 m wide. The first one that is not made of the edge begins the land."""
    shares = np.random.default_rng(seed).integers(0, 10_000, (*size, 6), dtype=np.uint16)
    ground = Ground(
        south=Degrees(50),
        west=Degrees(7),
        row_spacing=Degrees(down),
        column_spacing=Degrees(across),
        shares=shares,
        zenith=Degrees(30),
    )
    around = surroundings(ground)
    rows, columns = (
        round(float(wide) / narrow)
        for wide, narrow in ((around.row_spacing, down), (around.column_spacing, across))
    )
    assert rows == max(1, round(500 / down / 111_320))
    assert columns == max(1, round(500 / across / 111_320 / math.cos(math.radians(50))))
    inner = shares[: min(rows, size[0]), : min(columns, size[1])]
    if inner.shape[:2] == (rows, columns):
        assert around.shares[1, 1] == pytest.approx(inner.mean(axis=(0, 1)), abs=0.51)
    assert around.shares[0, 0].tolist() == shares[0, 0].tolist()
    assert around.shares[-1, -1].tolist() == shares[-1, -1].tolist()
    middles = float(around.south) + rows * down, float(around.west) + columns * across
    assert middles[0] == pytest.approx(50 + (rows - 1) / 2 * down)
    assert middles[1] == pytest.approx(7 + (columns - 1) / 2 * across)
    for count, block, points in zip(around.shares.shape[:2], (rows, columns), size, strict=True):
        assert (count - 1.5) * block - 0.5 >= points - 1
        assert (count - 3) * block <= points


@given(st.integers(0, 3), st.integers(0, 8000), st.floats(-80, 80))
def test_a_damaged_file_is_refused(missing: int, share: int, south: float) -> None:
    """Without one of its lines, the layers do not fill the grid."""
    names = "south,west,row_spacing,column_spacing,zenith,rows"
    lines = [names, f"{south},2,3,4,5,2", *[f"1,2,{share}"] * 12]
    ground = read_ground("\n".join(lines))
    assert ground.shares.shape == (2, 3, 6)
    assert (ground.shares[:, 2] == share).all()
    assert [float(one) for one in (ground.south, ground.west, ground.zenith)] == [south, 2, 5]
    assert [float(one) for one in (ground.row_spacing, ground.column_spacing)] == [3, 4]
    with pytest.raises(ValueError, match=r"reshape|zip|unpack"):
        read_ground("\n".join(lines[: missing and -missing] if missing % 2 else lines[:1]))
