"""Writes the tables of what droplets, smoke and dust do to light (SIM-004, SIM-016).

How water bends light and swallows it is from Segelstein (1981). Soot is as dark as Bond and
Bergstrom (2006) recommend for fresh soot. Real dust has rough grains, while these are spheres. They
send more light straight back to the Sun than real ones.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import sasktran2
from numpy.polynomial import legendre
from numpy.typing import NDArray
from sasktran2.mie.refractive import RefractiveIndex

from pact.bench.scenery.scattering import (
    HAZE_WAVELENGTH_NM,
    CloudCase,
    ScatteredLight,
    Spheres,
    scattered_by_layer,
    sphere_optics,
)
from pact.bench.scenery.tables import Edges, band_wavelengths
from pact.bench.world.air import SkyAngles
from pact.bench.world.layers import Particles, scattered_once
from pact.common.contracts.units import Degrees, Unitless

type Values = NDArray[np.float64]

WATER_BENDS = ((400, 500, 700, 1000, 1700), (1.350, 1.339, 1.329, 1.322, 1.307))
WATER_WAVES_NM = (400, 500, 600, 700, 800, *range(900, 1725, 25))
WATER_LOSSES = (
    *(1.58e-9, 9.23e-10, 9.69e-9, 3.37e-8, 1.25e-7, 4.88e-7, 1.08e-6, 2.90e-6, 3.48e-6, 3.00e-6),
    *(2.19e-6, 1.41e-6, 1.30e-6, 1.74e-6, 3.23e-6, 9.00e-6, 1.14e-5, 1.20e-5, 1.17e-5, 1.10e-5),
    *(1.11e-5, 1.40e-5, 2.04e-5, 4.08e-5, 6.60e-5, 1.56e-4, 3.40e-4, 3.63e-4, 3.16e-4, 2.24e-4),
    *(1.68e-4, 1.34e-4, 1.11e-4, 9.33e-5, 8.22e-5, 7.56e-5, 7.45e-5, 7.79e-5),
)
KINDS: Mapping[Particles, Spheres] = {
    Particles.DROPLETS: Spheres(
        radius_nm=5000.0,
        spread=1.4,
        index=RefractiveIndex(
            lambda wave: complex(
                np.interp(wave, *WATER_BENDS),
                -np.exp(np.interp(wave, WATER_WAVES_NM, np.log(WATER_LOSSES))),
            ),
            "water",
        ),
        moments=1200,
    ),
    Particles.SMOKE: Spheres(
        radius_nm=100.0,
        spread=1.7,
        index=RefractiveIndex(lambda _: 1.52 - 0.01j, "smoke"),
        moments=128,
    ),
    Particles.SOOT: Spheres(
        radius_nm=40.0,
        spread=1.7,
        index=RefractiveIndex(lambda _: 1.85 - 0.71j, "soot"),
        moments=128,
    ),
    Particles.DUST: Spheres(
        radius_nm=800.0,
        spread=2.0,
        index=RefractiveIndex(lambda _: 1.53 - 0.002j, "dust"),
        moments=1200,
    ),
}
TURNS = np.arange(0, 180.5, 0.5)


@dataclass(frozen=True, slots=True, kw_only=True)
class LayerNodes:
    """For which cases layers are computed. Everything between is interpolated.

    Attributes:
        depths: Of the layer, at 550 nm.
        zeniths: Of the Sun.
        views: Of the station.
        azimuths: 0 if the camera looks towards the Sun.
    """

    depths: tuple[Unitless, ...]
    zeniths: tuple[Degrees, ...]
    views: tuple[Degrees, ...]
    azimuths: tuple[Degrees, ...]


def _turned(optics: sasktran2.database.MieDatabase, wavelengths: Values) -> tuple[Values, Values]:
    """Find the strength of a depth, and a quarter of what is scattered by each of `TURNS`."""
    spheres = optics.load_ds().mean(["median_radius", "mode_width"])
    here = spheres.sel(wavelength_nm=wavelengths)
    strengths = here["xs_total"] / spheres["xs_total"].sel(wavelength_nm=HAZE_WAVELENGTH_NM)
    directions = legendre.legval(np.cos(np.radians(TURNS)), here["lm_a1"].to_numpy().T)
    shares = (here["xs_scattering"] / here["xs_total"]).to_numpy()
    return strengths.to_numpy(), directions * shares[:, None] / 4


def _kind_tables(
    bands: tuple[Edges, ...], nodes: LayerNodes, kind: Spheres, folder: Path
) -> tuple[Values, Values, Values]:
    """Compute one kind of particles.

    Returns the strengths by band, what is scattered once by band and turn, and the rest by band,
    depth and zenith: the total that gets through, what is sent back, and what every view and
    azimuth sees of light that is scattered more often.
    """
    waves = np.stack([band_wavelengths(edges) for edges in bands])
    views, azimuths = np.array(nodes.views, np.float64), np.array(nodes.azimuths, np.float64)
    optics = sphere_optics(kind, waves.ravel(), folder)

    def solved(depth: Unitless, zenith: Degrees) -> ScatteredLight:
        cloud = CloudCase(spheres=kind, depth=depth, zenith=zenith, wavelengths=waves.ravel())
        return scattered_by_layer(optics, cloud, views, azimuths)

    def averaged(numbers: Values) -> Values:
        means: Values = numbers.reshape(*waves.shape, -1).mean(axis=1)
        return means

    counted = -np.log(solved(1, Degrees(0)).directs)
    full, directions = _turned(optics, waves.ravel())
    strengths, once = averaged(counted)[:, 0], averaged(directions * (full / counted)[:, None])
    rest = []
    for depth, zenith in product(nodes.depths, nodes.zeniths):
        light = solved(depth, zenith)
        angles = SkyAngles(
            zeniths=np.full(len(views) * len(azimuths), float(zenith)),
            views=np.repeat(views, len(azimuths)),
            azimuths=np.tile(azimuths, len(views)),
        )
        single = scattered_once(TURNS, once, strengths, angles, np.full(len(angles.views), depth))
        seen = averaged(light.paths) / np.cos(np.radians(float(zenith)))
        rest.append(
            np.hstack(
                [averaged(light.totals), averaged(light.returns), np.maximum(seen - single, 0)]
            )
        )
    return strengths, once, np.stack(rest, axis=1)


def layer_table(
    bands: tuple[Edges, ...], nodes: LayerNodes, kinds: Mapping[Particles, Spheres], folder: Path
) -> tuple[str, str]:
    """Compute what layers of every kind of particles do to light.

    Args:
        bands: The narrow bands, color bands first.
        nodes: The cases.
        kinds: The particles of each kind.
        folder: Where their optics are kept.

    Returns:
        The contents of `layers.csv` and `spheres.csv`, which `read_layers` reads.
    """
    names = [f"{view:g}/{azimuth:g}" for view, azimuth in product(nodes.views, nodes.azimuths)]
    layers = [",".join(["particles,band,depth,zenith,total,return", *names])]
    spheres = [",".join(["particles,band,strength", *(f"{turn:g}" for turn in TURNS.tolist())])]
    for name, kind in kinds.items():
        strengths, once, rest = _kind_tables(bands, nodes, kind, folder / name)
        for band, numbers in enumerate(np.hstack([strengths[:, None], once]).tolist()):
            spheres.append(",".join([name, f"{band}", *(f"{one:.5g}" for one in numbers)]))
        cases = product(range(len(bands)), nodes.depths, nodes.zeniths)
        rows = rest.reshape(-1, rest.shape[-1]).tolist()
        for (band, depth, zenith), row in zip(cases, rows, strict=True):
            head = f"{name},{band},{depth:g},{zenith:g}"
            layers.append(",".join([head, *(f"{one:.4g}" for one in row)]))
    return "\n".join([*layers, ""]), "\n".join([*spheres, ""])
