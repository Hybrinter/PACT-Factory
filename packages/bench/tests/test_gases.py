"""Tests of what gases swallow, against a single line and the weight of the air."""

import json
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pact.bench.scenery import gases
from pact.bench.scenery.gases import fetch_lines, let_through, line_thickness, standard_column

LINE = (
    "1 7879.801775 1.019E-25 1.136E-04.04740.047  190.77480.78-.001680       a      0"
    "       X      0                Q 11Q 11     d66664552322011 710    23.0   23.0\n"
)
NUMBERS = {"H2O": 1, "CO2": 2, "CH4": 6, "O2": 7}
STRENGTH = 1.019e-25
PER_SQUARE_METER = 1e-4


class Hitran:
    """Stands in for the server, and gives every molecule one line of oxygen.

    Attributes:
        folder: Where the lines go.
        asked: The molecules that were asked for.
    """

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.asked: list[str] = []

    def fetch(
        self, molecule: str, kinds: list[int], low: float, high: float, **groups: list[str]
    ) -> None:
        """Write a file as HITRAN's own client does."""
        assert low < 1e7 / 1700
        assert high > 1e7 / 420
        assert groups == {"ParameterGroups": ["par_line"]}
        assert kinds
        assert {gases.hapi.ISO_ID[kind][gases.hapi.ISO_ID_INDEX["M"]] for kind in kinds} == {
            NUMBERS[molecule]
        }
        self.asked.append(molecule)
        line = f" {NUMBERS[molecule]}{LINE}"
        (self.folder / f"{molecule}.data").write_text(line, encoding="ascii")
        header = gases.hapi.HITRAN_DEFAULT_HEADER | {"table_name": molecule, "number_of_rows": 1}
        (self.folder / f"{molecule}.header").write_text(json.dumps(header), encoding="ascii")


@pytest.fixture(scope="module")
def hitran(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Hitran]:
    """Keep the lines of the tests apart from real ones."""
    root = tmp_path_factory.mktemp("lines")
    server = Hitran(root / "hitran_lines")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("SASKTRAN2_DATABASE_ROOT", str(root))
        patch.setattr(gases.hapi, "fetch_by_ids", server.fetch)
        fetch_lines(NUMBERS, server.folder)
        yield server


@given(
    st.lists(st.sampled_from(list(NUMBERS)), unique=True),
    st.lists(st.sampled_from(list(NUMBERS)), unique=True),
)
def test_only_missing_lines_are_fetched(first: list[str], second: list[str]) -> None:
    """A run that needs nothing new does not even open what is there, which takes long."""
    with TemporaryDirectory() as name, pytest.MonkeyPatch.context() as patch:
        server = Hitran(Path(name) / "new" / "lines")
        opened: list[str] = []
        patch.setattr(gases.hapi, "db_begin", opened.append)
        patch.setattr(gases.hapi, "fetch_by_ids", server.fetch)
        fetch_lines(first, server.folder)
        fetch_lines(second, server.folder)
        fetch_lines(first + second, server.folder)
        assert server.asked == list(dict.fromkeys(first + second))
        runs = bool(first) + bool(set(second) - set(first))
        assert opened == [str(server.folder)] * runs


def test_an_unreachable_server_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The next run then tries again."""
    monkeypatch.setattr(gases.hapi, "db_begin", Mock())
    monkeypatch.setattr(gases.hapi, "fetch_by_ids", Mock(side_effect=OSError("no network")))
    with pytest.raises(OSError, match="no network"):
        fetch_lines(["O2"], tmp_path)


@settings(deadline=None, max_examples=20)
@given(st.sampled_from(list(NUMBERS)), st.floats(0, 0.005), st.integers(500, 4000))
def test_a_line_swallows_what_its_strength_says(
    hitran: Hitran, molecule: str, shift: float, at_once: int
) -> None:
    """Whatever the pressure does to its shape, its area stays. Cold air changes it slightly."""
    assert molecule in hitran.asked
    column = standard_column()
    waves = np.arange(7869.8, 7889.8, 0.005) + shift
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(gases, "LINES_AT_ONCE", at_once)
        both = line_thickness(molecule, waves, column, np.array([0.0, 7000.0]))
    amounts = {"H2O": column.water, "CO2": 425e-6 * column.air, "CH4": 1.9e-6 * column.air}
    amount = amounts.get(molecule, 0.2095 * column.air).sum()
    expected = STRENGTH * PER_SQUARE_METER * amount
    for thickness in both:
        assert np.trapezoid(thickness, waves) == pytest.approx(expected, rel=0.2)
        assert waves[thickness.argmax()] == pytest.approx(7879.8, abs=0.02)
    assert both[1].max() > 1.5 * both[0].max()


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
    assert {0, 1000, 2000, 4000, 7000, 11_000, 16_000} < set(column.bottoms.tolist())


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
