"""The command `pact-scenery`, which prepares what the simulated scenes need.

It is run by hand, and only if the scenes have to change. `pact-scenery air FOLDER` makes the tables
of light in air. It keeps in the folder what the next run can use again, and `--jobs` says how many
cases it computes side by side. `pact-scenery land FOLDER` cuts the small piece of real land that
the tests look at, and writes it to the folder. `pact-scenery layers FOLDER` makes the tables of
droplets, smoke and dust, and keeps in the folder how a single particle scatters light.
`pact-scenery weather FOLDER` writes the weather over the small piece of land to the folder, for a
summer and a winter morning. `pact-scenery cameras FOLDER` makes the table of how the sensors of
both cameras answer to light, and keeps nothing in the folder.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import xarray
from numpy.typing import NDArray
from sasktran2.appconfig import database_root
from sasktran2.database import StandardDatabase
from sasktran2.solar import SolarModel

from pact.bench.replay.download import load_address
from pact.bench.scenery.gases import SHARES, WATER, fetch_lines, line_thickness, standard_column
from pact.bench.scenery.layers import KINDS, LayerNodes, layer_table
from pact.bench.scenery.patches import Area, grid_text, measured_heights, photographed, sampled
from pact.bench.scenery.responses import read_efficiencies, response_table
from pact.bench.scenery.tables import Nodes, gas_table, scattering_table
from pact.bench.scenery.weather import weather_texts
from pact.bench.world.air import NARROW_BANDS
from pact.common.contracts.images import Band
from pact.common.contracts.units import Degrees, Meters, Seconds

RECORDS = Path("packages/bench/src/pact/bench/world/records")
NODES = Nodes(
    hazes=(0, 0.1, 0.3, 0.6, 1),
    heights=tuple(map(Meters, (0, 1000, 2000, 4000, 7000, 11_000, 16_000))),
    zeniths=tuple(map(Degrees, (0, 20, 35, 50, 60, 70, 75, 80, 85))),
    views=tuple(map(Degrees, (0, 15, 30, 45, 55, 65, 72, 78))),
    azimuths=tuple(map(Degrees, (0, 20, 45, 70, 90, 115, 140, 160, 180))),
)
LAYER_NODES = LayerNodes(
    depths=(0.1, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64),
    zeniths=tuple(map(Degrees, (0, 20, 35, 50, 60, 70, 80, 85))),
    views=NODES.views,
    azimuths=NODES.azimuths,
)
MASSES = (0, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24)
AMOUNTS = {
    "vapor": (0, 0.2, 0.5, 1, 2, 5, 10, 20, 40, 80, 120, 160, 230, 320, 450, 640),
    "mixed": MASSES,
    "ozone": MASSES,
}
WAVENUMBER_STEP = 0.02
PHOTO = (
    "/vsicurl/https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/"
    "32/U/LB/2026/6/S2B_32ULB_20260620_0_L2A"
)
PHOTO_TAKEN_AT = Seconds(1_781_952_408)
HEIGHT_MODEL = (
    "/vsicurl/https://copernicus-dem-90m.s3.amazonaws.com/"
    "Copernicus_DSM_COG_30_N50_00_E007_00_DEM/Copernicus_DSM_COG_30_N50_00_E007_00_DEM.tif"
)
GEOID = "/vsicurl/https://cdn.proj.org/us_nga_egm08_25.tif"
COLORED = Area(
    south=Degrees(50.6532),
    west=Degrees(7.1797),
    row_spacing=Degrees(0.000185),
    column_spacing=Degrees(0.000292),
    rows=160,
    columns=160,
)
HILLY = Area(
    south=Degrees(50.64),
    west=Degrees(7.15),
    row_spacing=Degrees(1 / 1200),
    column_spacing=Degrees(1 / 800),
    rows=68,
    columns=86,
)
MORNINGS = {
    "summer.csv": (Seconds(1_781_949_600), Seconds(1_781_953_200)),
    "winter.csv": (Seconds(1_770_717_600), Seconds(1_770_721_200)),
}
OZONE_MOLECULES = 300 * 2.687e20
OZONE_KELVINS = 228.0

type Values = NDArray[np.float64]


@cache
def _sun() -> SolarModel:
    """Load the spectrum of the Sun (TSIS-1 HSRS), which is downloaded at the first use."""
    return SolarModel()


def _sunlight(nanometers: Values) -> Values:
    """Read the spectrum in watts per square meter and micrometer."""
    light: Values = 1000 * _sun().irradiance(nanometers.ravel()).reshape(nanometers.shape)
    return light


def _ozone_thickness(wavenumbers: Values) -> Values:
    """Read what a usual amount of ozone swallows. It lies so high that no ground changes it."""
    with xarray.open_dataset(StandardDatabase().path("cross_sections/o3/dbm.nc")) as data:
        known = data["xs"].sel(temperature=OZONE_KELVINS).fillna(0)
        area = np.interp(1e7 / wavenumbers, known["wavelength_nm"].to_numpy(), known.to_numpy())
    return np.tile(OZONE_MOLECULES * area, (len(NODES.heights), 1))


def _thickness(gas: str, wavenumbers: Values) -> Values:
    """Find the optical depth of one of the gases in `AMOUNTS`, for each height in `NODES`."""
    if gas == "ozone":
        return _ozone_thickness(wavenumbers)
    column = standard_column()
    molecules = (WATER,) if gas == "vapor" else tuple(SHARES)
    heights = np.array(NODES.heights, dtype=np.float64)
    parts = [line_thickness(one, wavenumbers, column, heights) for one in molecules]
    return np.sum(parts, axis=0)


def _write_air(folder: Path, jobs: int) -> None:
    """Compute the two tables of light in air, and replace the records."""
    bands = tuple(edges for camera in NARROW_BANDS.values() for edges in camera)
    fetch_lines([WATER, *SHARES], database_root() / "hitran_lines")
    gases = gas_table(bands, AMOUNTS, _thickness, _sunlight, WAVENUMBER_STEP)
    (RECORDS / "gases.csv").write_bytes(gases.encode())
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as pool:
        light = scattering_table(bands, NODES, _sunlight, folder, pool.map)
    (RECORDS / "air.csv").write_bytes(light.encode())


def _write_layers(folder: Path) -> None:
    """Compute the two tables of layers, and replace the records."""
    bands = tuple(edges for camera in NARROW_BANDS.values() for edges in camera)
    folder.mkdir(parents=True, exist_ok=True)
    layers, spheres = layer_table(bands, LAYER_NODES, KINDS, folder)
    (RECORDS / "layers.csv").write_bytes(layers.encode())
    (RECORDS / "spheres.csv").write_bytes(spheres.encode())


def _write_land(folder: Path) -> None:
    """Cut out the Rhine and the hills beside it near Bonn."""
    folder.mkdir(parents=True, exist_ok=True)
    ground = photographed(PHOTO, PHOTO_TAKEN_AT, COLORED)
    (folder / "ground.csv").write_bytes(grid_text(ground).encode())
    terrain = measured_heights(HEIGHT_MODEL, GEOID, HILLY)
    (folder / "terrain.csv").write_bytes(grid_text(terrain).encode())


def _write_weather(folder: Path) -> None:
    """Write down a warm and a cold morning over the small piece of land."""
    folder.mkdir(parents=True, exist_ok=True)
    place = np.array([[float(COLORED.south), float(COLORED.west)]])
    geoid = sampled(GEOID, replace(COLORED, rows=2, columns=2))[:1, 0]
    for name, moments in MORNINGS.items():
        (text,) = weather_texts(moments, place, geoid, load_address)
        (folder / name).write_bytes(text.encode())


def _write_cameras() -> None:
    """Compute how the sensors answer to light, and replace the record."""
    efficiencies = read_efficiencies((RECORDS / "efficiencies.csv").read_text(encoding="utf-8"))
    colors, infrared = NARROW_BANDS[Band.VISIBLE], NARROW_BANDS[Band.SWIR]
    table = response_table(efficiencies, colors, infrared, _sunlight)
    (RECORDS / "responses.csv").write_bytes(table.encode())


def main() -> None:
    """Run `pact-scenery`.

    Raises:
        SystemExit: If a file cannot be downloaded or written.
    """
    parser = argparse.ArgumentParser(prog="pact-scenery", description=__doc__)
    parser.add_argument("what", choices=["air", "cameras", "land", "layers", "weather"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    given = parser.parse_args()
    try:
        if given.what == "air":
            _write_air(given.folder, given.jobs)
        elif given.what == "cameras":
            _write_cameras()
        elif given.what == "land":
            _write_land(given.folder)
        elif given.what == "layers":
            _write_layers(given.folder)
        else:
            _write_weather(given.folder)
    except OSError as error:
        raise SystemExit(f"nothing prepared: {error}") from error
