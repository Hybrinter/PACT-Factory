"""Tests of light in air against formulas for thin air and a known thickness of the atmosphere."""

import math
from pathlib import Path
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pact.bench.scenery import scattering
from pact.bench.scenery.scattering import (
    HAZE,
    LAYER_THICKNESS,
    AirCase,
    _slabs,
    scattered,
    sphere_optics,
)
from pact.common.contracts.units import Degrees, Meters

WAVES = np.array([465.0, 550.0, 635.0, 1600.0])
SUNS = st.integers(0, 750).map(lambda tenths: tenths / 10)


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Keep the optics of the haze for all tests."""
    return tmp_path_factory.mktemp("haze")


def case(haze: float = 0, height: float = 0, zenith: float = 40) -> AirCase:
    """Describe the air over one surface."""
    return AirCase(haze=haze, height=Meters(height), zenith=Degrees(zenith))


def test_layers_clear_the_surface(monkeypatch: pytest.MonkeyPatch) -> None:
    """A repeated or descending height can hang the solver. Inspect its input first."""
    geometry, haze = Mock(), Mock()
    monkeypatch.setattr(scattering.sasktran2, "Geometry1D", geometry)
    monkeypatch.setattr(scattering.sasktran2.constituent, "ExtinctionScatterer", haze)
    monkeypatch.setattr(scattering, "_solved", Mock())
    for height, second in (
        (0, 250),
        (math.nextafter(950, 0), 1000),
        (950, 1250),
        (975, 1250),
        (1000, 1250),
    ):
        scattered(WAVES, Mock(), case(haze=0.4, height=height), np.zeros(1), np.zeros(1))
        levels = geometry.call_args.kwargs["altitude_grid_m"]
        assert levels[0] == height
        assert levels[1] == second
        assert (np.diff(levels) > 50).all()
        assert geometry.call_args.kwargs["solar_azimuth"] == 0
        _, heights, thickness, _ = haze.call_args.args
        assert np.array_equal(heights, levels)
        assert thickness[0] == pytest.approx(0.4 / 2000 * math.exp(-height / 2000))
        assert thickness[levels == 20_000] == pytest.approx(0.4 / 2000 * math.exp(-10))
        assert (thickness[levels > 20_000] == 0).all()


@settings(max_examples=10, deadline=None)
@given(SUNS, st.floats(0, 1), st.sampled_from([0.0, 1000.0, 5000.0]))
def test_air_and_haze_have_the_right_thickness(
    folder: Path, zenith: float, haze: float, height: float
) -> None:
    """Clear air has an optical depth of 0.097 at 550 nm, and haze thins out by e in 2 km."""
    optics = sphere_optics(HAZE, WAVES, folder)
    light = scattered(WAVES, optics, case(haze, height, zenith), np.zeros(1), np.zeros(1))
    above = 0.097 * math.exp(-height / 8200) + haze * math.exp(-height / 2000)
    expected = math.exp(-above / math.cos(math.radians(zenith)))
    assert light.directs[1] == pytest.approx(expected, rel=0.02)


@settings(max_examples=10, deadline=None)
@given(SUNS, SUNS, st.integers(0, 180))
def test_thin_air_scatters_as_rayleigh_said(
    folder: Path, zenith: float, view: float, azimuth: int
) -> None:
    """In the infrared, light is scattered once at most, more of it forwards and backwards."""
    light = scattered(
        WAVES,
        sphere_optics(HAZE, WAVES, folder),
        case(zenith=zenith),
        np.array([view]),
        np.array([azimuth]),
    )
    sun, up = math.cos(math.radians(zenith)), math.cos(math.radians(view))
    sines = math.sin(math.radians(zenith)) * math.sin(math.radians(view))
    bend = sines * math.cos(math.radians(azimuth)) - sun * up
    depth = 0.097 * (550 / 1600) ** 4.03
    assert light.paths[3, 0, 0] == pytest.approx(depth * 0.75 * (1 + bend**2) / (4 * up), rel=0.06)


@pytest.mark.parametrize(("zenith", "haze"), [(0, 0.3), (40, 1), (60, 0.1)])
def test_scattered_light_goes_up_or_down(folder: Path, zenith: float, haze: float) -> None:
    """Of what clear air takes from the direct light, half arrives anyway, and haze sends more."""
    optics = sphere_optics(HAZE, WAVES, folder)
    clear, hazy = (
        scattered(WAVES, optics, case(depth, 0, zenith), np.zeros(1), np.zeros(1))
        for depth in (0, haze)
    )
    lost = 1 - clear.directs
    assert clear.totals - clear.directs == pytest.approx(lost / 2, rel=0.03)
    assert (
        (hazy.totals - hazy.directs) / (1 - hazy.directs) > (clear.totals - clear.directs) / lost
    ).all()
    assert (hazy.totals < clear.totals).all()
    assert (hazy.returns > clear.returns).all()
    assert clear.returns == pytest.approx([0.147, 0.082, 0.049, 0.0013], rel=0.03)


@settings(max_examples=10, deadline=None)
@given(SUNS, st.integers(0, 180))
def test_straight_down_every_azimuth_is_the_same(folder: Path, zenith: float, azimuth: int) -> None:
    """Without care, sasktran2 finds no light at some of them."""
    turned = np.array([0.0, float(azimuth)])
    light = scattered(
        WAVES, sphere_optics(HAZE, WAVES, folder), case(0.1, 0, zenith), np.zeros(1), turned
    )
    assert light.paths[:, 0, 1] == pytest.approx(light.paths[:, 0, 0], rel=1e-3)


def test_haze_shines_most_around_the_sun(folder: Path) -> None:
    """Looking towards the Sun, and least at a right angle to its light."""
    optics = sphere_optics(HAZE, WAVES, folder)
    light = scattered(
        WAVES, optics, case(0.5, 0, 60), np.array([0.0, 60.0]), np.array([0.0, 90.0, 180.0])
    )
    assert light.paths.shape == (4, 2, 3)
    assert np.ptp(light.paths[:, 0], axis=1) == pytest.approx(0, abs=1e-6)
    assert (light.paths[:, 1, 0] > 1.5 * light.paths[:, 1, 1]).all()
    assert (light.paths[:, 1, 2] > light.paths[:, 1, 1]).any()


@settings(max_examples=12, deadline=None)
@given(st.integers(420, 1700))
def test_haze_thins_out_towards_the_infrared(folder: Path, nanometers: int) -> None:
    """By a power of the wavelength: 1.3 to 1.6 is usual in color, and more beyond."""
    waves = np.array([550.0, nanometers])
    optics = sphere_optics(HAZE, waves, folder)
    clear, hazy = (
        -np.log(scattered(waves, optics, case(depth, 0, 0), np.zeros(1), np.zeros(1)).directs)
        for depth in (0, 1)
    )
    thickness = (hazy - clear)[1]
    ends = [(nanometers / 550) ** -power for power in (1.2, 2.0)]
    assert min(ends) * 0.99 < thickness < max(ends) * 1.01


@given(st.floats(0.001, 100))
def test_layers_are_cut_thinnest_at_both_ends(depth: float) -> None:
    """Light enters and leaves there. In the middle, slabs may be thicker."""
    edges = _slabs(depth)
    slabs = np.diff(edges)
    assert len(slabs) == 40
    assert (edges[0], edges[-1]) == (0, LAYER_THICKNESS)
    assert slabs == pytest.approx(slabs[::-1])
    assert slabs.min() > 0
    assert slabs[0] * depth / LAYER_THICKNESS <= 0.0201
    assert slabs[0] / LAYER_THICKNESS == pytest.approx(min(0.02 / max(depth, 0.02), 1 / 80))
    assert slabs.max() < 0.2 * LAYER_THICKNESS


def test_light_needs_no_derivatives(monkeypatch: pytest.MonkeyPatch) -> None:
    """Asking for unused derivatives can add minutes to a single solve."""
    atmosphere, engine, geometry = MagicMock(), MagicMock(), Mock()
    geometry.return_value.altitudes.return_value = np.array([0, 1])
    atmosphere.return_value.storage.total_extinction = np.zeros((2, len(WAVES)))
    light = engine.return_value.calculate_radiance.return_value
    light.__getitem__.return_value.to_numpy.return_value = np.ones((len(WAVES), 1))
    monkeypatch.setattr(scattering.sasktran2, "Geometry1D", geometry)
    monkeypatch.setattr(scattering.sasktran2, "Engine", engine)
    monkeypatch.setattr(scattering.sasktran2, "Atmosphere", atmosphere)
    monkeypatch.setattr(scattering.sasktran2.constituent, "ExtinctionScatterer", Mock())
    standard = scattering.sasktran2.climatology.us76
    monkeypatch.setattr(standard, "add_us76_standard_atmosphere", Mock())
    scattered(WAVES, Mock(), case(), np.zeros(1), np.zeros(1))
    assert atmosphere.call_args.kwargs["calculate_derivatives"] is False
