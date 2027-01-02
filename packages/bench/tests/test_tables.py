"""Tests of the tables that `pact-scenery` writes, by reading them back."""

import math
import sys
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from typing import Self
from unittest.mock import Mock
from unittest.mock import call as mock_call

import numpy as np
import pytest
import xarray
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.scenery import command, patches
from pact.bench.scenery.patches import Area
from pact.bench.scenery.scattering import HAZE, AirCase, scattered, sphere_optics
from pact.bench.scenery.tables import Edges, Nodes, band_wavelengths, gas_table, scattering_table
from pact.bench.world.air import read_air
from pact.bench.world.ground import read_ground
from pact.bench.world.layers import Particles
from pact.bench.world.terrain import read_terrain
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


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Keep the optics of the haze for all tests."""
    return tmp_path_factory.mktemp("haze")


def expected_row(edges: Edges, nodes: Nodes, case: AirCase, folder: Path) -> list[float]:
    """Compute what a row has to hold after the case: means in which bright waves count more."""
    waves = band_wavelengths(edges)
    views, azimuths = (np.array(some, np.float64) for some in (nodes.views, nodes.azimuths))
    light = scattered(waves, sphere_optics(HAZE, waves, folder), case, views, azimuths)
    share = sunlight(waves) / sunlight(waves).sum()
    found = [share @ one for one in (light.directs, light.totals, light.returns)]
    paths = np.einsum("w,wva->va", share, light.paths).ravel()
    return [float(one) for one in (sunlight(waves).mean(), *found, *paths)]


@settings(max_examples=10, deadline=None)
@given(st.integers(0, 10), st.integers(0, 8000), st.integers(0, 80))
def test_a_row_holds_the_means_of_its_band(
    folder: Path, haze: int, height: int, zenith: int
) -> None:
    """With one case, each band has one row."""
    nodes = replace(
        NODES, hazes=(haze / 10,), heights=(Meters(height),), zeniths=(Degrees(zenith),)
    )
    lines = scattering_table(BANDS, nodes, sunlight, folder, one_by_one).splitlines()
    head = "band,haze,height,zenith,sunlight,direct,total,return,0/0,0/120,40/0,40/120"
    assert lines[0] == head
    assert len(lines) == 3
    case = AirCase(haze=haze / 10, height=Meters(height), zenith=Degrees(zenith))
    for band, (edges, line) in enumerate(zip(BANDS, lines[1:], strict=True)):
        row = [float(part) for part in line.split(",")]
        assert row[:4] == pytest.approx([band, haze / 10, height, zenith])
        assert row[4:] == pytest.approx(expected_row(edges, nodes, case, folder), rel=1e-3)


def test_the_table_holds_every_case(folder: Path) -> None:
    """The simulator finds each number at its place."""
    text = scattering_table(BANDS, NODES, sunlight, folder, one_by_one)
    tables = read_air(
        text,
        "band,gas,level,amount,share\n"
        + "".join(f"{band},vapor,{level},0,1\n" for band in range(2) for level in range(2)),
    )
    assert tables.hazes == pytest.approx(NODES.hazes)
    assert tables.heights == pytest.approx([0, 3000])
    assert tables.zeniths == pytest.approx([10, 50])
    assert tables.views == pytest.approx([0, 40])
    assert tables.azimuths == pytest.approx([0, 120])
    case = AirCase(haze=0.4, height=Meters(3000), zenith=Degrees(50))
    for band, edges in enumerate(BANDS):
        light, direct, total, back, *paths = expected_row(edges, NODES, case, folder)
        assert tables.sunlight[band] == pytest.approx(light, rel=1e-5)
        assert tables.directs[band, 1, 1, 1] == pytest.approx(direct, rel=1e-5)
        assert tables.totals[band, 1, 1, 1] == pytest.approx(total, rel=1e-5)
        assert tables.returns[band, 1, 1] == pytest.approx(back, rel=1e-3)
        assert tables.paths[band, 1, 1, 1].ravel() == pytest.approx(paths, rel=1e-3)


@settings(max_examples=20, deadline=None)
@given(st.floats(0.05, 0.95), st.floats(0.1, 5))
def test_gases_are_averaged_over_wavelengths(share: float, amount: float) -> None:
    """Steps are even in waves per centimeter, so a step in the red covers more wavelengths."""

    def thickness(gas: str, waves: NDArray[np.float64]) -> NDArray[np.float64]:
        edges = BANDS[0] if gas == "left" else BANDS[1]
        first, last = (1e9 * float(edge) for edge in edges)
        high = np.where(1e7 / waves > first + share * (last - first), 1.0, 0.0)
        return np.stack([np.zeros_like(waves), high])

    amounts = {"left": (0.0, amount), "right": (0.0, amount / 2, amount)}
    text = gas_table(BANDS, amounts, thickness, sunlight, 0.5)
    rows = text.splitlines()
    assert rows[0] == "band,gas,level,amount,share"
    parts = [row.split(",") for row in rows[1:]]
    assert {share for _, _, level, _, share in parts if level == "0"} == {"1"}
    found = {(band, gas): float(share) for band, gas, level, _, share in parts if level == "1"}
    assert len(rows) == 21
    for name, (first, last) in ((("0", "left"), (500, 560)), (("1", "right"), (1500, 1700))):
        edge = first + share * (last - first)
        dark = math.log(last / edge) / math.log(last / first)
        left = 1 - dark * (1 - math.exp(-amount))
        assert found[name] == pytest.approx(left, abs=0.003)
    assert found["1", "left"] == pytest.approx(math.exp(-amount), rel=1e-4)
    assert found["0", "right"] == pytest.approx(1)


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
    monkeypatch.setattr(
        command, "layer_table", Mock(side_effect=AssertionError("unexpected layers"))
    )
    monkeypatch.setattr(command, "_write_land", Mock(side_effect=AssertionError("unexpected land")))
    folder = tmp_path / "records"
    folder.mkdir()
    fetched: list[str] = []

    def line_thickness(
        molecule: str, waves: NDArray[np.float64], _: object, heights: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        assert molecule in fetched
        strength = {"H2O": 1, "O2": 0.1, "CO2": 0.2, "CH4": 0.3}[molecule]
        return strength * np.ones((len(heights), len(waves)))

    def fetch_lines(molecules: Iterable[str], lines: Path) -> None:
        assert lines.name == "hitran_lines"
        fetched.extend(molecules)

    def irradiance(nanometers: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.full_like(nanometers, 1.5)

    monkeypatch.setattr(command, "SolarModel", lambda: Mock(irradiance=irradiance))
    monkeypatch.setattr(command, "fetch_lines", fetch_lines)
    monkeypatch.setattr(command, "line_thickness", line_thickness)
    monkeypatch.setattr(command, "ProcessPoolExecutor", SameProcess)
    monkeypatch.setattr(command, "RECORDS", folder)
    nodes = Nodes(
        hazes=(0.2,),
        heights=(Meters(0),),
        zeniths=(Degrees(30),),
        views=(Degrees(0),),
        azimuths=(Degrees(0),),
    )
    monkeypatch.setattr(command, "NODES", nodes)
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


def test_each_command_calls_only_its_own_writer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catch a wrong turn before a writer tries to download data or build a full table."""
    writers = Mock()
    for name in ("air", "land", "layers", "weather"):
        monkeypatch.setattr(command, f"_write_{name}", getattr(writers, name))
    folder = Path("output")
    for name in ("air", "land", "layers", "weather"):
        monkeypatch.setattr(sys, "argv", ["pact-scenery", name, str(folder)])
        command.main()
    assert writers.mock_calls == [
        mock_call.air(folder, 2),
        mock_call.land(folder),
        mock_call.layers(folder),
        mock_call.weather(folder),
    ]


def run_command() -> None:
    """Only the requested writer has its downloads and computations set up for a test."""
    with pytest.MonkeyPatch.context() as patch:
        for name in vars(command):
            if name.startswith("_write_") and name != f"_write_{sys.argv[1]}":
                patch.setattr(command, name, Mock(side_effect=AssertionError(name)))
        command.main()


def test_the_command_makes_both_tables(records: Path) -> None:
    """The simulator can read them, and every gas is in its place."""
    run_command()
    assert SameProcess.jobs == 3
    tables = read_air(
        (records / "air.csv").read_text(encoding="utf-8"),
        (records / "gases.csv").read_text(encoding="utf-8"),
    )
    assert tables.sunlight == pytest.approx(np.full(9, 1500.0))
    assert tables.gases["vapor"][0, 0, 3] == pytest.approx(np.exp(-1), rel=1e-4)
    assert tables.amounts["vapor"][3] == 1
    assert tables.gases["mixed"][5, 0, 2] == pytest.approx(np.exp(-0.6), rel=1e-4)
    assert 0.9 < tables.gases["ozone"][0, 0, 2] < 0.97
    assert tables.gases["ozone"][0, 0, 2] < tables.gases["ozone"][2, 0, 2]
    assert tables.gases["ozone"][8, 0, 2] == 1


PHOTO_TAKEN_AT = 1_781_952_408


def test_a_failed_download_is_reported(records: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing is written then."""
    monkeypatch.setattr(command, "fetch_lines", Mock(side_effect=OSError("no network")))
    with pytest.raises(SystemExit, match="nothing prepared: no network"):
        run_command()
    assert not list(records.iterdir())


def test_the_command_makes_layers(records: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every kind of particles gets its tables, for all nine bands. They can be made again."""
    asked = Mock(return_value=("layers", "spheres"))
    monkeypatch.setattr(command, "layer_table", asked)
    monkeypatch.setattr(sys, "argv", ["pact-scenery", "layers", str(records / "new" / "mie")])
    run_command()
    run_command()
    assert (records / "layers.csv").read_text(encoding="utf-8") == "layers"
    assert (records / "spheres.csv").read_text(encoding="utf-8") == "spheres"
    bands, _, kinds, folder = asked.call_args.args
    assert len(bands) == 9
    assert set(kinds) == set(Particles)
    assert folder.is_dir()


def test_the_command_makes_the_responses(records: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One row for each kind of pixel. Infrared pixels have six bands and the others three."""
    rows = [f"{name},{wave},0.5" for name in ("red", "infrared") for wave in (400, 1700)]
    curves = "\n".join(["pixel,nanometers,share", *rows]) + "\n"
    (records / "efficiencies.csv").write_text(curves, encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["pact-scenery", "cameras", str(records)])
    command.main()
    lines = (records / "responses.csv").read_text(encoding="utf-8").splitlines()
    assert lines[0] == "pixel,band1,band2,band3,band4,band5,band6"
    assert [line.split(",")[0] for line in lines[1:]] == ["red", "infrared"]
    assert [sum(one != "" for one in line.split(",")) for line in lines[1:]] == [4, 7]


def test_the_command_cuts_out_land(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both files cover the same place, and the heights reach further. They can be made again."""
    asked: list[str] = []

    def sampled(address: str, area: Area, *_: object, **__: object) -> NDArray[np.float64]:
        asked.append(address)
        return np.full((area.rows, area.columns), 46.6)

    monkeypatch.setattr(
        command, "_write_layers", Mock(side_effect=AssertionError("unexpected layers"))
    )
    monkeypatch.setattr(command, "_write_air", Mock(side_effect=AssertionError("unexpected air")))
    monkeypatch.setattr(patches, "sampled", sampled)
    folder = tmp_path / "new" / "land"
    monkeypatch.setattr(sys, "argv", ["pact-scenery", "land", str(folder)])
    run_command()
    run_command()
    terrain = read_terrain((folder / "terrain.csv").read_text(encoding="utf-8"))
    ground = read_ground((folder / "ground.csv").read_text(encoding="utf-8"))
    assert terrain.heights.max() == pytest.approx(93.2)
    assert ground.shares.shape == (160, 160, 6)
    assert float(ground.zenith) == pytest.approx(28.66, abs=0.05)
    assert float(terrain.south) < float(ground.south)
    assert float(terrain.west) < float(ground.west)
    assert len(asked) == 16
    assert all(address.startswith("/vsicurl/https://") for address in asked)


def test_the_command_writes_down_the_weather(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two full hours of two mornings, over the piece of land."""
    sea = Mock(return_value=np.array([[46.6, 46.7], [46.8, 46.9]]))
    folder = tmp_path / "new" / "land"
    asked = Mock(side_effect=[("warm",), ("cold",)] * 2)
    monkeypatch.setattr(command, "sampled", sea)
    monkeypatch.setattr(command, "weather_texts", asked)
    monkeypatch.setattr(sys, "argv", ["pact-scenery", "weather", str(folder)])
    run_command()
    run_command()
    assert (folder / "summer.csv").read_text(encoding="utf-8") == "warm"
    assert (folder / "winter.csv").read_text(encoding="utf-8") == "cold"
    around = sea.call_args.args[1]
    assert (around.rows, around.columns) == (2, 2)
    for call in asked.call_args_list:
        moments, places, geoids, _ = call.args
        assert [float(one) % 3600 for one in moments] == [0, 0]
        assert places.tolist() == [[50.6532, 7.1797]]
        assert geoids.tolist() == [46.6]
    assert float(asked.call_args_list[0].args[0][1]) > PHOTO_TAKEN_AT


def test_the_command_explains_itself(
    records: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """By default it computes two cases side by side, and it makes nothing that it does not know."""
    monkeypatch.setattr(sys, "argv", ["pact-scenery", "air", str(records)])
    run_command()
    assert SameProcess.jobs == 2
    monkeypatch.setattr(sys, "argv", ["pact-scenery", "--help"])
    with pytest.raises(SystemExit):
        run_command()
    assert (
        "usage: pact-scenery [-h] [--jobs JOBS] {air,cameras,land,layers,weather} folder"
        in " ".join(capsys.readouterr().out.split())
    )
