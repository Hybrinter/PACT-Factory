"""Tests of the tables that `pact-scenery` writes, by reading them back."""

import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Self
from unittest.mock import Mock

import numpy as np
import pytest
import xarray
from hypothesis import given
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.scenery import command
from pact.bench.scenery.scattering import AirCase, haze_optics, scattered
from pact.bench.scenery.tables import Nodes, band_wavelengths, gas_table, scattering_table
from pact.bench.world.air import read_air
from pact.common.contracts.units import Degrees, Meters

NODES = Nodes(
    hazes=(0, 0.4),
    heights=(Meters(0), Meters(3000)),
    zeniths=(Degrees(10), Degrees(50)),
    views=(Degrees(0), Degrees(40)),
    azimuths=(Degrees(0), Degrees(120)),
)
BANDS = ((Meters(500e-9), Meters(560e-9)), (Meters(1500e-9), Meters(1700e-9)))


def sunlight(nanometers: NDArray[np.float64]) -> NDArray[np.float64]:
    """Let the light fall with the wavelength."""
    return 1e6 / nanometers


@given(st.floats(4e-7, 2e-6), st.floats(1e-9, 1e-7))
def test_wavelengths_stand_for_equal_parts(begin: float, width: float) -> None:
    """Their mean is the middle of the band, and the outer ones lie within it."""
    waves = band_wavelengths((Meters(begin), Meters(begin + width)))
    assert waves.mean() == pytest.approx(1e9 * (begin + width / 2))
    steps = np.diff(waves)
    assert steps == pytest.approx(steps[0])
    assert waves[0] - 1e9 * begin == pytest.approx(steps[0] / 2)


def test_the_table_holds_every_case(tmp_path: Path) -> None:
    """Each number is the mean over its band, in which brighter wavelengths count more."""
    text = scattering_table(BANDS, NODES, sunlight, tmp_path, one_by_one)
    gases = "band,gas,amount,share\n0,vapor,0,1\n1,vapor,0,1\n"
    tables = read_air(text, gases)
    assert tables.hazes == pytest.approx(NODES.hazes)
    assert tables.heights == pytest.approx([0, 3000])
    assert tables.zeniths == pytest.approx([10, 50])
    assert tables.views == pytest.approx([0, 40])
    assert tables.azimuths == pytest.approx([0, 120])
    case = AirCase(haze=0.4, height=Meters(3000), zenith=Degrees(50))
    for band, edges in enumerate(BANDS):
        waves = band_wavelengths(edges)
        light = scattered(waves, haze_optics(waves, tmp_path), case, tables.views, tables.azimuths)
        weights = sunlight(waves) / sunlight(waves).sum()
        assert tables.sunlight[band] == pytest.approx(sunlight(waves).mean(), rel=1e-5)
        assert tables.directs[band, 1, 1, 1] == pytest.approx(weights @ light.directs, rel=1e-5)
        assert tables.totals[band, 1, 1, 1] == pytest.approx(weights @ light.totals, rel=1e-5)
        assert tables.returns[band, 1, 1] == pytest.approx(weights @ light.returns, rel=1e-3)
        paths = np.einsum("w,wva->va", weights, light.paths)
        assert tables.paths[band, 1, 1, 1] == pytest.approx(paths, rel=1e-3)


def test_gases_are_averaged_over_wavelengths(tmp_path: Path) -> None:
    """Steps are even in waves per centimeter, so a step in the red covers more wavelengths."""
    assert tmp_path.exists()

    def thickness(gas: str, waves: NDArray[np.float64]) -> NDArray[np.float64]:
        edge = 1e7 / (530 if gas == "left" else 1550)
        return np.where(waves < edge, 50.0, 0.0)

    amounts = {"left": (0.0, 1.0), "right": (0.0, 0.5, 1.0)}
    rows = gas_table(BANDS, amounts, thickness, sunlight, 1).splitlines()
    assert rows[0] == "band,gas,amount,share"
    found = {tuple(row.split(",")[:3]): float(row.split(",")[3]) for row in rows[1:]}
    assert len(found) == 10
    assert found["0", "left", "0"] == pytest.approx(1)
    assert found["0", "left", "1"] == pytest.approx(np.log(530 / 500) / np.log(560 / 500), rel=0.01)
    assert found["1", "right", "1"] == pytest.approx(
        np.log(1550 / 1500) / np.log(1700 / 1500), rel=0.01
    )
    assert found["1", "left", "1"] == pytest.approx(0, abs=1e-6)


def one_by_one[Task, Result](
    function: Callable[[Task], Result], tasks: Iterable[Task], /
) -> Iterable[Result]:
    """Run every case here."""
    return [function(task) for task in tasks]


class SameProcess:
    """Runs every case here, and notes how many were to run side by side."""

    jobs = 0

    def __init__(self, jobs: int, mp_context: object) -> None:
        assert mp_context is not None
        type(self).jobs = jobs
        self.map = one_by_one

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        pass


@pytest.fixture
def records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run the command in miniature, with made-up gases and sunlight."""
    folder = tmp_path / "records"
    folder.mkdir()
    fetched: list[str] = []

    def line_thickness(molecule: str, waves: NDArray[np.float64], _: object) -> NDArray[np.float64]:
        assert molecule in fetched
        return np.full_like(waves, {"H2O": 1, "O2": 0.1, "CO2": 0.2, "CH4": 0.3}[molecule])

    def fetch_lines(molecules: Iterable[str], _: Path) -> None:
        fetched.extend(molecules)

    def irradiance(nanometers: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.full_like(nanometers, 1.5)

    monkeypatch.setattr(command, "SolarModel", lambda: Mock(irradiance=irradiance))
    monkeypatch.setattr(command, "fetch_lines", fetch_lines)
    monkeypatch.setattr(command, "line_thickness", line_thickness)
    monkeypatch.setattr(command, "ProcessPoolExecutor", SameProcess)
    monkeypatch.setattr(command, "RECORDS", folder)
    monkeypatch.setattr(command, "NODES", NODES)
    monkeypatch.setattr(command, "WAVENUMBER_STEP", 50)
    ozone = tmp_path / "ozone.nc"
    xarray.Dataset(
        {"xs": (("temperature", "wavelength_nm"), [[9.0, 9.0], [1e-24, np.nan]])},
        {"temperature": [218.0, 228.0], "wavelength_nm": [300.0, 900.0]},
    ).to_netcdf(ozone)
    monkeypatch.setattr(command, "StandardDatabase", lambda: Mock(path=Mock(return_value=ozone)))
    command._sun.cache_clear()
    monkeypatch.setattr(sys, "argv", ["pact-scenery", "air", str(tmp_path), "--jobs", "3"])
    return folder


def test_the_command_makes_both_tables(records: Path) -> None:
    """The simulator can read them, and every gas is in its place."""
    command.main()
    assert SameProcess.jobs == 3
    tables = read_air(
        (records / "air.csv").read_text(encoding="utf-8"),
        (records / "gases.csv").read_text(encoding="utf-8"),
    )
    assert tables.sunlight == pytest.approx(np.full(9, 1500.0))
    assert tables.gases["vapor"][0, 3] == pytest.approx(np.exp(-1), rel=1e-4)
    assert tables.amounts["vapor"][3] == 1
    assert tables.gases["mixed"][5, 2] == pytest.approx(np.exp(-0.6), rel=1e-4)
    assert 0.9 < tables.gases["ozone"][0, 2] < 0.97
    assert tables.gases["ozone"][0, 2] < tables.gases["ozone"][2, 2]
    assert tables.gases["ozone"][8, 2] == 1


def test_a_failed_download_is_reported(records: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing is written then."""
    monkeypatch.setattr(command, "fetch_lines", Mock(side_effect=OSError("no network")))
    with pytest.raises(SystemExit, match="no tables: no network"):
        command.main()
    assert not list(records.iterdir())
