"""Tests of what gases swallow, against a single line and the weight of the air."""

import json
from pathlib import Path

import hapi
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.bench.scenery import gases
from pact.bench.scenery.gases import fetch_lines, let_through, line_thickness, standard_column

LINE = (
    " 71 7879.801775 1.019E-25 1.136E-04.04740.047  190.77480.78-.001680       a      0"
    "       X      0                Q 11Q 11     d66664552322011 710    23.0   23.0\n"
)
STRENGTH = 1.019e-25
PER_SQUARE_METER = 1e-4


def write_line(folder: Path, molecule: str, kinds: list[int]) -> None:
    """Stand in for HITRAN with one line of oxygen."""
    assert kinds == {"O2": [36, 37, 38], "H2O": [1, 2, 3, 4, 5, 6, 129]}.get(molecule, kinds)
    assert kinds
    (folder / f"{molecule}.data").write_text(LINE, encoding="ascii")
    header = hapi.HITRAN_DEFAULT_HEADER | {"table_name": molecule, "number_of_rows": 1}
    (folder / f"{molecule}.header").write_text(json.dumps(header), encoding="ascii")


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep the lines of a test apart from real ones, and count what is fetched."""
    monkeypatch.setenv("SASKTRAN2_DATABASE_ROOT", str(tmp_path))
    return tmp_path / "hitran_lines"


@pytest.fixture
def fetched(root: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """List the molecules that were asked for."""
    asked: list[str] = []

    def fetch(molecule: str, kinds: list[int], low: float, high: float, **_: object) -> None:
        assert low < 1e4 / 1.7
        assert high > 1e4 / 0.42
        asked.append(molecule)
        write_line(root, molecule, kinds)

    monkeypatch.setattr(hapi, "fetch_by_ids", fetch)
    return asked


def test_only_missing_lines_are_fetched(root: Path, fetched: list[str]) -> None:
    """A second run needs no network."""
    fetch_lines(["O2", "CO2"], root)
    assert fetched == ["O2", "CO2"]
    fetch_lines(["CO2", "O2", "H2O"], root)
    assert fetched == ["O2", "CO2", "H2O"]


def test_a_line_swallows_what_its_strength_says(
    root: Path, fetched: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever the pressure does to its shape, its area stays. Cold air changes it slightly."""
    fetch_lines(["O2"], root)
    assert fetched
    column = standard_column()
    waves = np.arange(7869.8, 7889.8, 0.005)
    whole = line_thickness("O2", waves, column)
    expected = STRENGTH * PER_SQUARE_METER * 0.2095 * column.air.sum()
    assert np.trapezoid(whole, waves) == pytest.approx(expected, rel=0.1)
    assert waves[whole.argmax()] == pytest.approx(7879.8, abs=0.02)
    monkeypatch.setattr(gases, "LINES_AT_ONCE", 700)
    assert line_thickness("O2", waves, column) == pytest.approx(whole, rel=1e-3)


def test_the_column_weighs_what_air_and_water_weigh() -> None:
    """Ten tons of air and 1 mm of water lie on every square meter."""
    column = standard_column()
    assert column.air.sum() * 0.0289647 / 6.02214e23 == pytest.approx(10_332, rel=0.005)
    assert column.water.sum() * 0.01801528 / 6.02214e23 == pytest.approx(1)
    assert np.average(column.pressures, weights=column.water) == pytest.approx(80_000, rel=0.03)
    assert column.pressures[0] == pytest.approx(98_200, rel=0.01)
    assert (np.diff(column.pressures) < 0).all()
    assert column.temperatures[0] == pytest.approx(286.5, abs=0.1)
    assert column.temperatures[-1] == 216.65


@given(
    st.lists(st.floats(0, 5), min_size=3, max_size=3),
    st.lists(st.floats(0.1, 2), min_size=3, max_size=3),
    st.floats(0, 4),
)
def test_the_average_counts_bright_parts_more(
    thickness: list[float], sunlight: list[float], amount: float
) -> None:
    """Nothing is lost without gas, and a band never gets darker than its darkest part."""
    depths, light = np.array(thickness), np.array(sunlight)
    none, some = let_through(depths, light, np.array([0, amount]))
    assert none == pytest.approx(1)
    lit = sum(one * np.exp(-amount * depth) for one, depth in zip(light, depths, strict=True))
    assert some == pytest.approx(lit / sum(light))
