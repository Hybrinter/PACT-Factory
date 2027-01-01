"""The command `pact-scenery`, which prepares what the simulated scenes need.

It is run by hand, and only if the scenes have to change. `pact-scenery air FOLDER` makes the tables
of light in air. It keeps in the folder what the next run can use again, and `--jobs` says how many
cases it computes side by side.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import xarray
from numpy.typing import NDArray
from sasktran2.appconfig import database_root
from sasktran2.database import StandardDatabase
from sasktran2.solar import SolarModel

from pact.bench.scenery.gases import SHARES, WATER, fetch_lines, line_thickness, standard_column
from pact.bench.scenery.tables import Nodes, gas_table, scattering_table
from pact.bench.world.air import NARROW_BANDS
from pact.common.contracts.units import Degrees, Meters

RECORDS = Path("packages/bench/src/pact/bench/world/records")
NODES = Nodes(
    hazes=(0, 0.1, 0.3, 0.6, 1),
    heights=tuple(map(Meters, (0, 1000, 2000, 4000, 7000, 11_000, 16_000))),
    zeniths=tuple(map(Degrees, (0, 20, 35, 50, 60, 70, 75, 80, 85))),
    views=tuple(map(Degrees, (0, 15, 30, 45, 55, 65, 72, 78))),
    azimuths=tuple(map(Degrees, (0, 20, 45, 70, 90, 115, 140, 160, 180))),
)
MASSES = (0, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24)
AMOUNTS = {
    "vapor": (0, 0.2, 0.5, 1, 2, 5, 10, 20, 40, 80, 120, 160, 230, 320, 450, 640),
    "mixed": MASSES,
    "ozone": MASSES,
}
WAVENUMBER_STEP = 0.02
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


def main() -> None:
    """Run `pact-scenery`.

    Raises:
        SystemExit: If a file cannot be downloaded or written.
    """
    parser = argparse.ArgumentParser(prog="pact-scenery", description=__doc__)
    parser.add_argument("what", choices=["air"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--jobs", type=int, default=2)
    given = parser.parse_args()
    bands = tuple(edges for camera in NARROW_BANDS.values() for edges in camera)
    try:
        fetch_lines([WATER, *SHARES], database_root() / "hitran_lines")
        gases = gas_table(bands, AMOUNTS, _thickness, _sunlight, WAVENUMBER_STEP)
        (RECORDS / "gases.csv").write_bytes(gases.encode())
        with ProcessPoolExecutor(given.jobs, mp_context=get_context("spawn")) as pool:
            light = scattering_table(bands, NODES, _sunlight, given.folder, pool.map)
        (RECORDS / "air.csv").write_bytes(light.encode())
    except OSError as error:
        raise SystemExit(f"no tables: {error}") from error
