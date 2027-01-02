"""Computes how clear and hazy air scatters light, with sasktran2 (SIM-004).

The air is that of the US Standard Atmosphere of 1976. The haze is of the kind that is common over
land: spheres of 60 nm median radius, spread by a factor of 1.9, that swallow 7% of the light they
meet. It thins out by a factor of e with every 2 km of height. Europe's own processing takes the air
out of the images of Sentinel-2. Put back with this air, the typical brightness of four scenes comes
out within 4% in color and 8% in the infrared. So the two models of air agree; that does not show
that both are right. Gases are left out, as `pact.bench.scenery.gases` computes what they swallow.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sasktran2
from numpy.typing import NDArray
from sasktran2.constituent.base import Constituent
from sasktran2.mie.distribution import LogNormalDistribution
from sasktran2.mie.refractive import RefractiveIndex

from pact.common.contracts.units import Degrees, Meters, Unitless

HAZE_DEPTH = 2000.0
HAZE_TOP = 20_000.0
HAZE_WAVELENGTH_NM = 550.0
STREAMS = 16
LAYER_THICKNESS = 100.0
SLABS = 40
THINNEST_SLAB = 0.02
BRIGHT_GROUND = 0.5
EARTH_RADIUS = 6_371_000.0
SPACE = 60_000.0
LEAST_VIEW = 1e-3
LEAST_STEP = 50.0
NEARBY = (0.999, 1.001)
LAYERS = np.concatenate(
    [
        np.arange(0, 4000, 250.0),
        np.arange(4000, 10_000, 500.0),
        np.arange(10_000, 30_000, 2000.0),
        np.arange(30_000, SPACE + 1, 5000.0),
    ]
)

type Values = NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True)
class AirCase:
    """One state of the air, over one surface.

    Attributes:
        haze: Its optical depth from sea level up, at 550 nm.
        height: Of the surface above sea level.
        zenith: How far the Sun is from straight up, below 90 degrees.
    """

    haze: Unitless
    height: Meters
    zenith: Degrees


@dataclass(frozen=True, slots=True, kw_only=True)
class Spheres:
    """One kind of particles.

    Attributes:
        radius_nm: Half of them are smaller.
        spread: By which factor sizes typically differ from it.
        index: The refractive index. Its imaginary part says how much light they swallow.
        moments: How many terms describe in which directions they scatter. Large ones need more.
    """

    radius_nm: Unitless
    spread: Unitless
    index: RefractiveIndex
    moments: int


HAZE = Spheres(
    radius_nm=60.0, spread=1.9, index=RefractiveIndex(lambda _: 1.47 - 0.012j, "haze"), moments=128
)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class CloudCase:
    """An even layer of particles in the sunlight.

    Attributes:
        spheres: Of what it consists.
        depth: Its optical depth straight down, at 550 nm.
        zenith: How far the Sun is from straight up, below 90 degrees.
        wavelengths: In nanometers.
    """

    spheres: Spheres
    depth: Unitless
    zenith: Degrees
    wavelengths: Values


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ScatteredLight:
    """What air above a surface does to light. The first axis is the wavelength.

    Attributes:
        paths: Light that the air over a black surface sends to space, as a share of what a white
            surface would send that faces the Sun in space. Axes: wavelength, view, azimuth.
        directs: The share of sunlight that comes through without being scattered.
        totals: The same, scattered light included.
        returns: The share of light from the surface that the air sends back down.
    """

    paths: Values
    directs: Values
    totals: Values
    returns: Values


def sphere_optics(
    spheres: Spheres, wavelengths: Values, folder: Path
) -> sasktran2.database.MieDatabase:
    """Work out how one particle scatters light, as a sphere (Mie).

    Args:
        spheres: Their sizes and what they consist of.
        wavelengths: In nanometers.
        folder: Keeps the result for the next time. Each kind of spheres needs its own.

    Returns:
        What `scattered` and `scattered_by_layer` need for these wavelengths.
    """
    return sasktran2.database.MieDatabase(
        LogNormalDistribution(),
        spheres.index,
        np.union1d(wavelengths, [HAZE_WAVELENGTH_NM]),
        db_root=folder,
        max_legendre_moments=spheres.moments,
        median_radius=[share * spheres.radius_nm for share in NEARBY],
        mode_width=[share * spheres.spread for share in NEARBY],
    )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Sight:
    """Where the Sun and the eyes stand, and at which height the flow of light is measured."""

    sun: Unitless
    views: Values
    azimuths: Values
    height: Meters

    @property
    def size(self) -> tuple[int, int]:
        """Count the views and the azimuths."""
        return len(self.views), len(self.azimuths)


def _settings(moments: int) -> sasktran2.Config:
    """Choose the method: discrete ordinates, in layers that follow the round Earth."""
    settings = sasktran2.Config()
    settings.multiple_scatter_source = sasktran2.MultipleScatterSource.DiscreteOrdinates
    settings.num_streams = STREAMS
    settings.num_singlescatter_moments = moments
    settings.delta_m_scaling = True
    settings.flux_types = [sasktran2.FluxType.Downwelling, sasktran2.FluxType.Upwelling]
    settings.log_level = sasktran2.LogLevel.Off
    return settings


def _eyes(sight: _Sight) -> sasktran2.ViewingGeometry:
    """Look down from every view and azimuth."""
    eyes = sasktran2.ViewingGeometry()
    for view in np.cos(np.radians(np.maximum(sight.views, LEAST_VIEW))):
        for azimuth in np.radians(sight.azimuths):
            eyes.add_ray(sasktran2.GroundViewingSolar(sight.sun, azimuth, view, SPACE))
    eyes.add_flux_observer(sasktran2.FluxObserverSolar(sight.sun, float(sight.height)))
    return eyes


def _floating(
    optics: sasktran2.database.MieDatabase, spheres: Spheres, heights: Values, thickness: Values
) -> sasktran2.constituent.ExtinctionScatterer:
    """Spread particles over some heights, with an optical depth for each meter at 550 nm."""
    return sasktran2.constituent.ExtinctionScatterer(
        optics,
        heights,
        thickness,
        HAZE_WAVELENGTH_NM,
        median_radius=np.full(len(heights), spheres.radius_nm),
        mode_width=np.full(len(heights), spheres.spread),
    )


def _solved(
    shape: sasktran2.Geometry1D,
    moments: int,
    wavelengths: Values,
    parts: tuple[Constituent, ...],
    sight: _Sight,
) -> ScatteredLight:
    """Compute the light over a black and a bright surface, and compare them."""
    settings = _settings(moments)
    engine = sasktran2.Engine(settings, shape, _eyes(sight))
    air = sasktran2.Atmosphere(
        shape, settings, wavelengths_nm=wavelengths, calculate_derivatives=False
    )
    sasktran2.climatology.us76.add_us76_standard_atmosphere(air)
    for part in parts:
        air[type(part).__name__] = part
    air["surface"] = sasktran2.constituent.LambertianSurface(0)
    black = engine.calculate_radiance(air)
    air["surface"] = sasktran2.constituent.LambertianSurface(BRIGHT_GROUND)
    bright = engine.calculate_radiance(air)
    falling, more_falling, rising = (
        flow.to_numpy()[:, 0]
        for flow in (
            black["downwelling_flux"],
            bright["downwelling_flux"],
            bright["upwelling_flux"],
        )
    )
    heights = shape.altitudes()
    directs = np.exp(-np.trapezoid(air.storage.total_extinction, heights, axis=0) / sight.sun)
    return ScatteredLight(
        paths=np.pi * black["radiance"].to_numpy().reshape(-1, *sight.size),
        directs=directs,
        totals=directs + falling / sight.sun,
        returns=(more_falling - falling) / rising,
    )


def scattered(
    wavelengths: Values,
    optics: sasktran2.database.MieDatabase,
    case: AirCase,
    views: Values,
    azimuths: Values,
) -> ScatteredLight:
    """Follow sunlight through the air above a surface.

    Args:
        wavelengths: In nanometers.
        optics: From `haze_optics`, for at least these wavelengths.
        case: The air, the surface and the Sun.
        views: How far the eye in space is from straight up, in degrees. Exactly straight up is
            moved by `LEAST_VIEW`, because sasktran2 then finds no light at some azimuths.
        azimuths: 0 if the eye looks towards the Sun, 180 if it has it in the back.

    Returns:
        What the air does, for each wavelength.
    """
    sun = float(np.cos(np.radians(float(case.zenith))))
    layers = np.concatenate(
        [[float(case.height)], LAYERS[float(case.height) + LEAST_STEP < LAYERS]]
    )
    shape = sasktran2.Geometry1D(
        cos_sza=sun,
        solar_azimuth=0,
        earth_radius_m=EARTH_RADIUS,
        altitude_grid_m=layers,
        interpolation_method=sasktran2.InterpolationMethod.LinearInterpolation,
        geometry_type=sasktran2.GeometryType.PseudoSpherical,
    )
    thickness = np.where(layers > HAZE_TOP, 0, np.exp(-layers / HAZE_DEPTH))
    haze = _floating(optics, HAZE, layers, case.haze / HAZE_DEPTH * thickness)
    sight = _Sight(sun=sun, views=views, azimuths=azimuths, height=case.height)
    parts = sasktran2.constituent.Rayleigh(), haze
    return _solved(shape, HAZE.moments, wavelengths, parts, sight)


def _slabs(depth: Unitless) -> Values:
    """Cut a layer into slabs, the thinnest at its top and bottom, and give their edges in meters.

    sasktran2 takes the light inside a slab as even on its way to the eye. In one thick slab, soot
    would look up to 4 times too bright.
    """
    half = SLABS // 2
    thinnest = min(THINNEST_SLAB / max(float(depth), THINNEST_SLAB), 1 / (4 * half))
    rises = np.geomspace(thinnest, 0.5, half)
    return LAYER_THICKNESS * np.concatenate([[0], rises, 1 - rises[-2::-1], [1]])


def scattered_by_layer(
    optics: sasktran2.database.MieDatabase, cloud: CloudCase, views: Values, azimuths: Values
) -> ScatteredLight:
    """Follow sunlight through an even layer of particles without any air.

    Light that hardly changes its direction counts as not scattered, because it still shows what
    lies behind the layer.

    Args:
        optics: What `sphere_optics` gave for the kind of particles in `cloud`.
        cloud: The layer and the Sun.
        views: How far the eye above it is from straight up, in degrees.
        azimuths: 0 if the eye looks towards the Sun, 180 if it has it in the back.

    Returns:
        What the layer does, for each wavelength in `wavelengths` of `cloud`.
    """
    sun = float(np.cos(np.radians(float(cloud.zenith))))
    heights = _slabs(cloud.depth)
    shape = sasktran2.Geometry1D(
        cos_sza=sun,
        solar_azimuth=0,
        earth_radius_m=EARTH_RADIUS,
        altitude_grid_m=heights,
        interpolation_method=sasktran2.InterpolationMethod.LinearInterpolation,
        geometry_type=sasktran2.GeometryType.PlaneParallel,
    )
    thickness = np.full(len(heights), float(cloud.depth) / LAYER_THICKNESS)
    parts = (_floating(optics, cloud.spheres, heights, thickness),)
    sight = _Sight(sun=sun, views=views, azimuths=azimuths, height=Meters(0))
    return _solved(shape, cloud.spheres.moments, cloud.wavelengths, parts, sight)
