"""Tests of light in droplets, smoke and dust, against the full computation and simple limits."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray
from sasktran2.mie.refractive import RefractiveIndex

from pact.bench.scenery.layers import KINDS, TURNS, LayerNodes, layer_table
from pact.bench.scenery.scattering import (
    CloudCase,
    ScatteredLight,
    Spheres,
    scattered_by_layer,
    sphere_optics,
)
from pact.bench.scenery.tables import band_wavelengths
from pact.bench.world.air import NARROW_BANDS, SkyAngles
from pact.bench.world.layers import (
    Particles,
    layer_light,
    layer_tables,
    read_layers,
    scattered_once,
)
from pact.common.contracts.images import Band
from pact.common.contracts.units import Degrees

BANDS = tuple(edges for camera in NARROW_BANDS.values() for edges in camera)
CLEAN = Spheres(
    radius_nm=100.0, spread=1.7, index=RefractiveIndex(lambda _: 1.5 + 0j, "clean"), moments=64
)
MINIATURE = LayerNodes(
    depths=(0.3, 1, 3, 9),
    zeniths=(Degrees(0), Degrees(40)),
    views=(Degrees(0), Degrees(50)),
    azimuths=(Degrees(0), Degrees(90), Degrees(180)),
)

type Values = NDArray[np.float64]


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Keep the optics of the particles for all tests."""
    return tmp_path_factory.mktemp("particles")


def solved(
    folder: Path, kind: Spheres, waves: Values, depth: float, sky: tuple[float, float, float]
) -> ScatteredLight:
    """Compute one layer in full, for one Sun, view and azimuth."""
    optics = sphere_optics(kind, waves, folder)
    case = CloudCase(spheres=kind, depth=depth, zenith=Degrees(sky[0]), wavelengths=waves)
    return scattered_by_layer(optics, case, np.array([sky[1]]), np.array([sky[2]]))


def angles(*skies: tuple[float, float, float]) -> SkyAngles:
    """Look at one layer from each direction."""
    zeniths, views, azimuths = np.array(skies, dtype=np.float64).T
    return SkyAngles(zeniths=zeniths, views=views, azimuths=azimuths)


@settings(max_examples=12, deadline=None)
@given(
    st.sampled_from([Particles.SMOKE, Particles.SOOT]),
    st.sampled_from(list(Band)),
    st.floats(math.log(0.03), math.log(64)),
    st.tuples(st.floats(0, 80), st.floats(0, 70), st.floats(0, 180)),
)
def test_tables_give_what_the_full_computation_gives(
    folder: Path, kind: Particles, band: Band, size: float, sky: tuple[float, float, float]
) -> None:
    """Of 120 cases for each kind of particles, 95% were within 3%. The worst was off by 9%."""
    waves = np.stack([band_wavelengths(edges) for edges in NARROW_BANDS[band]])
    depth, rounded = math.exp(size), (round(sky[0], 3), round(sky[1], 3), sky[2])
    light = solved(folder / f"{kind}-{band}", KINDS[kind], waves.ravel(), depth, rounded)
    found = layer_light(layer_tables()[kind], band, angles(rounded), np.array([depth]))

    def averaged(numbers: Values) -> Values:
        means: Values = numbers.reshape(waves.shape).mean(axis=1)
        return means

    expected = averaged(light.paths) / math.cos(math.radians(rounded[0]))
    assert found.reflections[0] == pytest.approx(expected, rel=0.2, abs=1e-4)
    assert found.sun_directs[0] == pytest.approx(averaged(light.directs), abs=0.01)
    assert found.sun_totals[0] == pytest.approx(averaged(light.totals), abs=0.03)
    assert found.returns[0] == pytest.approx(averaged(light.returns), abs=0.01)


@given(
    st.sampled_from(list(Particles)),
    st.sampled_from(list(Band)),
    st.tuples(st.floats(0, 85), st.floats(0, 75), st.floats(0, 180)),
    st.floats(0.001, 100),
)
def test_thick_layers_hide_more(
    kind: Particles, band: Band, sky: tuple[float, float, float], depth: float
) -> None:
    """A layer without depth changes nothing, and the way back is the same as the way there."""
    swapped = sky[1], sky[0], sky[2]
    depths = np.array([0, depth, 1.3 * depth, depth])
    found = layer_light(layer_tables()[kind], band, angles(sky, sky, sky, swapped), depths)
    assert found.reflections[0] == pytest.approx(0, abs=1e-12)
    assert found.returns[0] == pytest.approx(0, abs=1e-12)
    for shares in (found.directs, found.totals, found.sun_directs, found.sun_totals):
        assert shares[0] == pytest.approx(1)
        assert (shares[2] <= shares[1] + 1e-9).all()
        assert (shares[1:] > 0).all() or depth > 20
    assert found.directs[1] == pytest.approx(found.sun_directs[3])
    assert found.totals[1] == pytest.approx(found.sun_totals[3])
    assert (found.returns[2] >= found.returns[1] - 1e-3).all()
    assert (found.totals[1] >= found.directs[1] - 1e-3).all()


def test_droplets_are_bright_and_soot_is_dark() -> None:
    """A thick white cloud reflects most light in color, and soot swallows it."""
    sky = angles((40, 0, 90))
    bright, pale, dark = (
        layer_light(layer_tables()[kind], Band.VISIBLE, sky, np.array([30.0])).reflections[0]
        for kind in (Particles.DROPLETS, Particles.SMOKE, Particles.SOOT)
    )
    assert (bright > 0.7).all()
    assert (bright > 1.5 * pale).all()
    assert (pale > 5 * dark).all()


@settings(max_examples=10, deadline=None)
@given(st.floats(0.1, 20))
def test_clean_particles_swallow_nothing(folder: Path, depth: float) -> None:
    """What does not get through from every side is sent back."""
    waves = np.array([465.0, 1600.0])
    points, weights = np.polynomial.legendre.leggauss(6)
    cosines = (points + 1) / 2
    totals = [
        solved(
            folder / "clean", CLEAN, waves, depth, (math.degrees(math.acos(cosine)), 0, 0)
        ).totals
        for cosine in cosines.tolist()
    ]
    through = np.sum(np.array(totals) * (weights * cosines)[:, None], axis=0)
    back = solved(folder / "clean", CLEAN, waves, depth, (30, 0, 0)).returns
    assert through + back == pytest.approx(np.ones(2), abs=0.005)


def test_the_eye_sees_all_light_that_comes_back(folder: Path) -> None:
    """Clean particles swallow nothing: what every eye above sees and what gets through add up."""
    waves = np.array([465.0, 1600.0])
    optics = sphere_optics(CLEAN, waves, folder / "clean")
    points, weights = np.polynomial.legendre.leggauss(8)
    cosines, azimuths = (points + 1) / 2, np.arange(7.5, 180, 15)
    views = np.degrees(np.arccos(cosines))
    for depth, zenith in ((0.3, 20), (3, 80), (30, 60), (30, 85)):
        case = CloudCase(spheres=CLEAN, depth=depth, zenith=Degrees(zenith), wavelengths=waves)
        light = scattered_by_layer(optics, case, views, azimuths)
        seen = light.paths.mean(axis=2) @ (weights * cosines) / math.cos(math.radians(zenith))
        assert seen + light.totals == pytest.approx(np.ones(2), abs=0.01)


@settings(max_examples=15, deadline=None)
@given(
    st.sampled_from([Particles.SMOKE, Particles.SOOT]),
    st.floats(0.1, 64),
    st.tuples(st.floats(0, 84), st.floats(0, 77), st.floats(0, 180)),
)
def test_light_takes_the_same_way_back(
    folder: Path, kind: Particles, depth: float, sky: tuple[float, float, float]
) -> None:
    """Sun and eye can change places, in the full computation and in the tables."""
    waves = band_wavelengths(BANDS[1])
    there, back = (
        (round(sky[0], 3), round(sky[1], 3), sky[2]),
        (round(sky[1], 3), round(sky[0], 3), sky[2]),
    )
    full = [
        solved(folder / f"{kind}-green", KINDS[kind], waves, depth, way).paths.ravel()
        / math.cos(math.radians(way[0]))
        for way in (there, back)
    ]
    assert full[0] == pytest.approx(full[1], rel=0.02, abs=1e-4)
    found = layer_light(layer_tables()[kind], Band.VISIBLE, angles(there, back), np.full(2, depth))
    if sky[0] < 78:
        assert found.reflections[0] == pytest.approx(found.reflections[1], rel=0.05, abs=1e-3)


@given(
    st.sampled_from(list(Particles)), st.floats(85, 180), st.floats(0, 180), st.floats(0.01, 100)
)
def test_a_sun_below_the_horizon_counts_as_a_low_one(
    kind: Particles, zenith: float, azimuth: float, depth: float
) -> None:
    """The air lets no sunlight through then, so this only has to stay finite."""
    sky = angles((zenith, 30, azimuth), (85, 30, azimuth))
    found = layer_light(layer_tables()[kind], Band.SWIR, sky, np.full(2, depth))
    for shares in (found.reflections, found.sun_directs, found.sun_totals):
        assert ((shares >= 0) & (shares <= 3)).all()
        assert shares[0] == pytest.approx(shares[1])


@given(st.floats(0, 80), st.floats(0, 80), st.floats(0, 180), st.floats(1e-5, 1e-3))
def test_a_thin_layer_scatters_once(
    zenith: float, view: float, azimuth: float, depth: float
) -> None:
    """It looks brighter at a slant, and the particle decides by how much light is turned aside."""
    sun, eye = math.cos(math.radians(zenith)), math.cos(math.radians(view))
    level = math.sin(math.radians(zenith)) * math.sin(math.radians(view))
    turned = math.degrees(math.acos(level * math.cos(math.radians(azimuth)) - sun * eye))
    once = np.stack([0.25 * np.ones_like(TURNS), TURNS])
    share = scattered_once(
        TURNS, once, np.array([1.0, 2.0]), angles((zenith, view, azimuth)), np.array([depth])
    )
    expected = depth / (sun * eye)
    assert share[:, 0] == pytest.approx([0.25 * expected, 2 * turned * expected], rel=0.02)


@settings(max_examples=10, deadline=None)
@given(st.sampled_from(MINIATURE.depths), st.integers(0, 11), st.floats(200, 400))
def test_new_tables_hold_every_case(folder: Path, depth: float, which: int, size: float) -> None:
    """Compare the chosen depth without solving the other three each time."""
    check_layer(folder, replace(MINIATURE, depths=(depth,)), depth, which, size)


def test_depths_keep_their_place_in_a_full_grid(folder: Path) -> None:
    check_layer(folder, MINIATURE, 3, 11, 300)


def check_layer(folder: Path, nodes: LayerNodes, depth: float, which: int, size: float) -> None:
    """Once and often add up to what the full computation gives at the nodes."""
    kind = Spheres(
        radius_nm=float(round(size)),
        spread=1.5,
        index=RefractiveIndex(lambda _: 1.5 - 0.02j, "test"),
        moments=64,
    )
    place = folder / f"{round(size)}"
    bands = BANDS[1], BANDS[8]
    layers, spheres = layer_table(bands, nodes, {Particles.DUST: kind}, place)
    table = read_layers(layers, spheres)[Particles.DUST]
    zenith, view, azimuth = np.unravel_index(which, (2, 2, 3))
    sky = (
        float(MINIATURE.zeniths[zenith]),
        float(MINIATURE.views[view]),
        float(MINIATURE.azimuths[azimuth]),
    )
    waves = np.stack([band_wavelengths(edges) for edges in bands])
    light = solved(place / Particles.DUST, kind, waves.ravel(), depth, sky)
    level = nodes.depths.index(depth)
    single = scattered_once(
        table.turns, table.once, table.strengths, angles(sky), np.array([depth])
    )[:, 0]
    seen = light.paths.reshape(waves.shape).mean(axis=1) / math.cos(math.radians(sky[0]))
    often = table.often[:, level, zenith, view, azimuth]
    assert single + often == pytest.approx(seen, rel=2e-3, abs=1e-4)
    assert (often > 0).all()
    for numbers, known in (
        (light.totals, table.totals[:, level, zenith]),
        (light.returns, table.returns[:, level]),
    ):
        assert known == pytest.approx(numbers.reshape(waves.shape).mean(axis=1), rel=1e-3, abs=1e-4)
    slant = -np.log(light.directs).reshape(waves.shape).mean(axis=1)
    assert table.strengths * depth == pytest.approx(
        slant * math.cos(math.radians(sky[0])), rel=1e-4
    )
    particle = sphere_optics(kind, waves.ravel(), place / Particles.DUST).load_ds()
    particle = particle.mean(["median_radius", "mode_width"])
    scattering = particle["xs_scattering"].sel(wavelength_nm=waves.ravel()).to_numpy()
    scattering /= float(particle["xs_total"].sel(wavelength_nm=550))
    ring = np.sin(np.radians(table.turns)) * np.radians(0.5)
    assert 2 * table.strengths * (table.once @ ring) == pytest.approx(
        scattering.reshape(waves.shape).mean(axis=1), rel=0.01
    )
    assert layers.startswith("particles,band,depth,zenith,total,return,0/0,0/90,0/180,50/0,")
    assert spheres.startswith("particles,band,strength,0,0.5,1,")
    damaged = "\n".join(layers.splitlines()[:-1])
    with pytest.raises(ValueError, match="reshape"):
        read_layers(damaged, spheres)


def test_one_layer_of_clear_spheres(folder: Path) -> None:
    """Keep a single row of the full calculation as a check on both tables and their units."""
    grid = LayerNodes(
        depths=(0.3,), zeniths=(Degrees(40),), views=(Degrees(50),), azimuths=(Degrees(90),)
    )
    layers, spheres = layer_table((BANDS[1],), grid, {Particles.DUST: CLEAN}, folder)
    header, row = layers.splitlines()
    assert header == "particles,band,depth,zenith,total,return,50/90"
    assert row.startswith("dust,0,0.3,40,")
    assert list(map(float, row.split(",")[4:])) == pytest.approx(
        [0.9492, 0.09433, 0.0198], rel=0.01
    )
    names, values = spheres.splitlines()
    assert names.startswith("particles,band,strength,0,0.5,1,")
    assert names.endswith(",179.5,180")
    assert values.startswith("dust,0,")
    strength, *turned = map(float, values.split(",")[2:])
    assert strength == pytest.approx(1.0003, rel=0.001)
    assert len(turned) == 361
    assert turned[::180] == pytest.approx([2.8798, 0.06274, 0.06314], rel=0.01)
