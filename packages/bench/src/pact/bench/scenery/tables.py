"""Writes the tables of light in air that the simulator reads (SIM-004)."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pact.bench.replay.samples import RunAll
from pact.bench.scenery.gases import let_through
from pact.bench.scenery.scattering import HAZE, AirCase, scattered, sphere_optics
from pact.bench.world.air import ROW_HEAD
from pact.common.contracts.units import Degrees, Meters, Unitless

WAVELENGTHS_PER_BAND = 3
NANOMETERS = 1e9
HEAD = "band,haze,height,zenith,sunlight,direct,total,return"

type Values = NDArray[np.float64]
type Sunlight = Callable[[Values], Values]
type Edges = tuple[Meters, Meters]


@dataclass(frozen=True, slots=True, kw_only=True)
class Nodes:
    """For which cases light is computed. Everything between is interpolated.

    Attributes:
        hazes: Optical depths of haze at 550 nm, from sea level up.
        heights: Of the surface below the air.
        zeniths: Of the Sun, and also of the station, as light loses the same on both ways.
        views: Of the station, where it sees light that the air scatters.
        azimuths: 0 if the camera looks towards the Sun.
    """

    hazes: tuple[Unitless, ...]
    heights: tuple[Meters, ...]
    zeniths: tuple[Degrees, ...]
    views: tuple[Degrees, ...]
    azimuths: tuple[Degrees, ...]


def band_wavelengths(edges: Edges) -> Values:
    """Choose the wavelengths that stand for a narrow band.

    Args:
        edges: Where it begins and ends.

    Returns:
        Nanometers, evenly spread over the middles of equal parts.
    """
    first, last = (NANOMETERS * float(edge) for edge in edges)
    parts = (np.arange(WAVELENGTHS_PER_BAND) + 0.5) / WAVELENGTHS_PER_BAND
    return first + (last - first) * parts


def _rows(
    bands: tuple[Edges, ...],
    nodes: Nodes,
    sunlight: Sunlight,
    folder: Path,
    case: AirCase,
) -> Values:
    """Compute one case for all bands at once, one row each."""
    waves = np.stack([band_wavelengths(edges) for edges in bands])
    weights = sunlight(waves)
    light = scattered(
        waves.ravel(),
        sphere_optics(HAZE, waves.ravel(), folder),
        case,
        np.array(nodes.views, np.float64),
        np.array(nodes.azimuths, np.float64),
    )
    found = np.column_stack(
        [
            light.directs,
            light.totals,
            light.returns,
            light.paths.reshape(waves.size, -1),
        ]
    ).reshape(*waves.shape, -1)
    means = np.einsum("bw,bwv->bv", weights, found) / weights.sum(axis=1, keepdims=True)
    same = np.tile([float(case.haze), float(case.height), float(case.zenith)], (len(bands), 1))
    return np.column_stack([np.arange(len(bands)), same, weights.mean(axis=1), means])


def scattering_table(
    bands: tuple[Edges, ...], nodes: Nodes, sunlight: Sunlight, folder: Path, run_all: RunAll
) -> str:
    """Compute what air does in every case.

    Args:
        bands: The narrow bands, color bands first.
        nodes: The cases.
        sunlight: Gives watts per square meter and micrometer outside the air, for nanometers.
        folder: Where the optics of the haze are kept.
        run_all: Applies a function to every case, in order; for example side by side.

    Returns:
        The contents of `air.csv`, which `read_air` reads.
    """
    waves = np.concatenate([band_wavelengths(edges) for edges in bands])
    sphere_optics(HAZE, waves, folder)
    cases = [
        AirCase(haze=haze, height=height, zenith=zenith)
        for haze, height, zenith in product(nodes.hazes, nodes.heights, nodes.zeniths)
    ]
    compute = partial(_rows, bands, nodes, sunlight, folder)
    rows = np.stack(list(run_all(compute, cases)), axis=1).reshape(len(bands) * len(cases), -1)
    angles = [f"{view:g}/{azimuth:g}" for view in nodes.views for azimuth in nodes.azimuths]
    head = ",".join([HEAD, *angles])
    lines = [
        ",".join(
            [f"{value:.6g}" for value in row[:ROW_HEAD]]
            + [f"{value:.4g}" for value in row[ROW_HEAD:]]
        )
        for row in rows.tolist()
    ]
    return "\n".join([head, *lines, ""])


def gas_table(
    bands: tuple[Edges, ...],
    amounts: Mapping[str, tuple[Unitless, ...]],
    thickness: Callable[[str, Values], Values],
    sunlight: Sunlight,
    step: Unitless,
) -> str:
    """Compute what gases swallow in every band.

    Args:
        bands: The same as for `scattering_table`.
        amounts: For each gas, the amounts to compute.
        thickness: Gives the optical depth of a gas for an amount of 1 above each height of the
            table, at some wavenumbers. Axes: height, wavenumber.
        sunlight: The same as for `scattering_table`.
        step: From one wavenumber to the next, in waves per centimeter. Lines are 0.05 wide or more
            near the ground.

    Returns:
        The contents of `gases.csv`, which `read_air` reads.
    """
    lines = ["band,gas,level,amount,share"]
    for band, edges in enumerate(bands):
        last, first = (1e7 / (NANOMETERS * float(edge)) for edge in edges)
        waves = np.arange(first, last, step)
        weights = sunlight(1e7 / waves) / waves**2
        for gas, some in amounts.items():
            for level, depths in enumerate(thickness(gas, waves)):
                shares = let_through(depths, weights, np.array(some, np.float64))
                lines += [
                    f"{band},{gas},{level},{amount:g},{share:.5g}"
                    for amount, share in zip(some, shares.tolist(), strict=True)
                ]
    return "\n".join([*lines, ""])
