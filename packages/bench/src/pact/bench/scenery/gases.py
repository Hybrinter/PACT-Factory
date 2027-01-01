"""Computes how much light gases swallow, line by line, from the HITRAN database (SIM-004).

HITRAN's own client, `hapi`, is written in a way that Python warns about when it first compiles it.
Only that warning is ignored, and only while it is loaded.
"""

import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sasktran2
from numpy.typing import NDArray

from pact.bench.world.air import AIR_DEPTH, VAPOR_DEPTH
from pact.common.contracts.units import Unitless

with warnings.catch_warnings():
    warnings.simplefilter("ignore", SyntaxWarning)
    import hapi

AVOGADRO = 6.02214076e23
GRAVITY = 9.80665
GROUND_PRESSURE = 101_325.0
GROUND_TEMPERATURE = 288.15
COOLING = 0.0065
COLDEST = 216.65
AIR_KILOGRAMS, WATER_KILOGRAMS = 0.0289647, 0.01801528
SHARES: Mapping[str, Unitless] = {"O2": 0.2095, "CO2": 425e-6, "CH4": 1.9e-6}
WATER = "H2O"
LINE_RANGE = (5600.0, 25_000.0)
LINES_AT_ONCE, MARGIN = 20_000, 50
EDGES = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 5.5, 7, 9, 11, 13.5, 16, 20, 30, 50]) * 1000

type Values = NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class AirColumn:
    """Air above one square meter at the sea, cut into layers.

    Attributes:
        bottoms: Where each layer begins, in meters above the sea.
        pressures: In the middle of each layer, in pascals.
        temperatures: There, in kelvins.
        air: Molecules in each layer.
        water: Molecules of vapor in each layer, if 1 mm of water is in all of them.
    """

    bottoms: Values
    pressures: Values
    temperatures: Values
    air: Values
    water: Values


def standard_column() -> AirColumn:
    """Describe the air of middle latitudes.

    Returns:
        Layers up to 50 km. Vapor thins out faster than air.
    """
    middles = (EDGES[1:] + EDGES[:-1]) / 2
    pressures = GROUND_PRESSURE * np.exp(-EDGES / AIR_DEPTH)
    vapor = -np.diff(np.exp(-EDGES / VAPOR_DEPTH))
    return AirColumn(
        bottoms=EDGES[:-1],
        pressures=GROUND_PRESSURE * np.exp(-middles / AIR_DEPTH),
        temperatures=np.maximum(GROUND_TEMPERATURE - COOLING * middles, COLDEST),
        air=-np.diff(pressures) / GRAVITY / AIR_KILOGRAMS * AVOGADRO,
        water=vapor / vapor.sum() / WATER_KILOGRAMS * AVOGADRO,
    )


def fetch_lines(molecules: Iterable[str], folder: Path) -> None:
    """Download the spectral lines that lie within our bands, unless they are there already.

    Args:
        molecules: As HITRAN writes them.
        folder: Where sasktran2 looks for lines.

    Raises:
        OSError: If HITRAN cannot be reached.
    """
    missing = [name for name in molecules if not (folder / f"{name}.header").exists()]
    if not missing:
        return
    folder.mkdir(parents=True, exist_ok=True)
    hapi.db_begin(str(folder))
    name = hapi.ISO_ID_INDEX["mol_name"]
    for molecule in missing:
        kinds = [number for number, row in hapi.ISO_ID.items() if row[name] == molecule]
        hapi.fetch_by_ids(molecule, kinds, *LINE_RANGE, ParameterGroups=["par_line"])


def line_thickness(
    molecule: str, wavenumbers: Values, column: AirColumn, heights: Values
) -> Values:
    """Add up what every line of a molecule swallows.

    High up, the pressure is low and the lines are narrow, so the same gas swallows less. Lines are
    computed in blocks, which overlap by `MARGIN`, as sasktran2 is wrong close to the ends of one.

    Args:
        molecule: As HITRAN writes it, such as `H2O`. `fetch_lines` has to have fetched it.
        wavenumbers: At least two, in waves per centimeter, rising. Near the
            ground, lines are 0.05 to 0.2 wide.
        column: The air. Of water it holds 1 mm.
        heights: Where to begin, in meters above the sea. Each has to be the bottom of a layer.

    Returns:
        The optical depth straight up for each height and wavenumber, if as much gas as above the
        sea lay above that height.
    """
    lines = sasktran2.optical.HITRANAbsorber(molecule)
    amounts = column.water if molecule == WATER else SHARES[molecule] * column.air
    swallowed = []
    for first in range(0, len(wavenumbers), LINES_AT_ONCE):
        begin = max(0, first - MARGIN)
        block = wavenumbers[begin : first + LINES_AT_ONCE + MARGIN]
        sizes = lines.cross_sections(
            1e7 / block,
            np.zeros_like(column.pressures),
            temperature_k=column.temperatures,
            pressure_pa=column.pressures,
        )
        swallowed.append(sizes[:, first - begin :][:, :LINES_AT_ONCE])
    above = np.where(column.bottoms >= heights[:, None], amounts, 0)
    above *= amounts.sum() / above.sum(axis=1, keepdims=True)
    thickness: Values = above @ np.concatenate(swallowed, axis=1)
    return thickness


def let_through(thickness: Values, sunlight: Values, amounts: Values) -> Values:
    """Average over a band what gets through a gas.

    The average falls more slowly than each part of it, because the lines go dark first.

    Args:
        thickness: The optical depth for an amount of 1, at evenly spaced points of the band.
        sunlight: How much each point counts.
        amounts: How much gas the light crosses.

    Returns:
        The share that gets through, for each amount.
    """
    weights = sunlight / sunlight.sum()
    return np.array([float(weights @ np.exp(-amount * thickness)) for amount in amounts])
