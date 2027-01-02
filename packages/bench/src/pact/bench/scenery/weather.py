"""The weather of real hours over some places, from ERA5 (SIM-016).

ERA5 is the best estimate of the past weather by the European weather centre, on a grid of a quarter
of a degree for every hour. Google keeps a copy that anybody can read, one file for each number and
hour, which holds the whole world.

ERA5 does not say how restless the air is. That follows from how fast the wind rubs over the ground,
how much the ground heats the air and how high this stirring reaches, by common formulas for the
spread of smoke (those of the American model AERMOD).
"""

from collections.abc import Callable, Mapping, Sequence

import numpy as np
from numcodecs import Blosc
from numpy.typing import NDArray

from pact.bench.world.rise import WARMTH
from pact.bench.world.weather import GRAVITY, most_vapor
from pact.common.contracts.units import Meters, Seconds, Unitless

STORE = (
    "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
)
FIRST_HOUR = Seconds(-2_208_988_800)
HOUR = 3600
GRID = (721, 1440)
PRESSURES = 100.0 * np.array(
    [
        *(1, 2, 3, 5, 7, 10, 20, 30, 50, 70, 100, 125, 150, 175, 200, 225, 250, 300, 350, 400),
        *(450, 500, 550, 600, 650, 700, 750, 775, 800, 825, 850, 875, 900, 925, 950, 975, 1000),
    ]
)
HIGHEST = 30_000.0
PROFILES = (
    "geopotential",
    "temperature",
    "specific_humidity",
    "u_component_of_wind",
    "v_component_of_wind",
)
SURFACES = (
    "geopotential_at_surface",
    "surface_pressure",
    "2m_temperature",
    "2m_dewpoint_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "boundary_layer_height",
    "friction_velocity",
    "instantaneous_surface_sensible_heat_flux",
)
EARTH_RADIUS = 6_371_000.0
LOW_WIND = 10.0
CLEARANCE = 20.0
DENSITY = 1.2
CALM_GUST = 0.2
CALM_LIFT = 0.05
SMALLEST_EDDY = 10.0
LEAST_HOLD = 1e-3

type Values = NDArray[np.float64]


def era5_numbers(
    name: str, moment: Seconds, places: Values, load: Callable[[str], bytes]
) -> Values:
    """Read one number of ERA5 over some places.

    Args:
        name: As ERA5 calls it, such as `temperature`.
        moment: A full hour, in UTC since 1970.
        places: The latitude and longitude of each place in degrees, one row for each.
        load: Reads a file from the network.

    Returns:
        One row for each pressure level, from thin to thick air, or a single row; and one column for
        each place, evenly blended between the four points of ERA5 around it.

    Raises:
        OSError: If the file cannot be read.
        ValueError: If `moment` is no full hour.
    """
    hour, rest = divmod(float(moment) - float(FIRST_HOUR), HOUR)
    if rest:
        raise ValueError(f"ERA5 knows only full hours, not {moment}")
    chunk = f"{hour:.0f}.0.0" + ".0" * (name in PROFILES)
    world = np.frombuffer(Blosc().decode(load(f"{STORE}/{name}/{chunk}")), "<f4").reshape(-1, *GRID)
    south = (90 - places[:, 0]) / 180 * (GRID[0] - 1)
    east = places[:, 1] % 360 / 360 * GRID[1]
    rows = np.minimum(south.astype(np.int64), GRID[0] - 2)
    columns = np.minimum(east.astype(np.int64), GRID[1] - 1)
    beside = (columns + 1) % GRID[1]
    down, across = south - rows, east - columns
    above, below = (
        (1 - across) * world[:, row, columns] + across * world[:, row, beside]
        for row in (rows, rows + 1)
    )
    found: Values = (1 - down) * above + down * below
    return found


def _unrest(above: Values, surface: Mapping[str, Unitless]) -> tuple[Values, Values]:
    """Estimate how much the wind differs from its mean to the side and upwards, by height."""
    ceiling = float(surface["boundary_layer_height"])
    rubbing = float(surface["friction_velocity"]) ** 2 * np.clip(1 - above / ceiling, 0, 1)
    heating = max(-float(surface["instantaneous_surface_sensible_heat_flux"]), 0)
    warmth = float(surface["2m_temperature"])
    bubbling = np.cbrt(GRAVITY / warmth * heating / (DENSITY * WARMTH) * ceiling) ** 2
    bubbling = bubbling * np.clip((1.2 - above / ceiling) / 0.2, 0, 1)
    low = np.minimum(1, 4.6 * np.cbrt(above / ceiling) ** 2)
    return (
        np.sqrt(3.6 * rubbing + 0.35 * bubbling + CALM_GUST**2),
        np.sqrt(1.7 * rubbing + 0.35 * bubbling * low + CALM_LIFT**2),
    )


def _column(profile: Values, surface: Mapping[str, Unitless], geoid: Meters) -> Values:
    """Put the air over one place together, one row for each level in the order of `WeatherColumn`."""
    flat = np.append(float(surface["geopotential_at_surface"]), profile[0]) / GRAVITY
    heights = EARTH_RADIUS * flat / (EARTH_RADIUS - flat)
    push, warmth = float(surface["surface_pressure"]), float(surface["2m_temperature"])
    dew = np.array([float(surface["2m_dewpoint_temperature"])])
    vapor = most_vapor(dew, np.array([push]))
    low = [
        heights[0] + LOW_WIND,
        push - DENSITY * GRAVITY * LOW_WIND,
        warmth - GRAVITY / WARMTH * LOW_WIND,
        vapor[0],
        float(surface["10m_u_component_of_wind"]),
        float(surface["10m_v_component_of_wind"]),
    ]
    levels = np.stack([heights[1:], PRESSURES, *profile[1:]])
    ground = [heights[0], push, warmth, vapor[0], 0, 0]
    rows = np.column_stack([ground, low, levels[:, ::-1]])
    above = rows[0] - heights[0]
    gusts, lifts = _unrest(np.maximum(above, 0), surface)
    ceiling = float(surface["boundary_layer_height"])
    holding = np.gradient(rows[2] + GRAVITY / WARMTH * rows[0], rows[0]) * GRAVITY / rows[2]
    eddies = np.where(
        above < ceiling,
        np.minimum(0.4 * above, 0.25 * ceiling),
        lifts / np.sqrt(np.maximum(holding, LEAST_HOLD**2)),
    )
    rows[0] += float(geoid)
    top = np.full(len(above), heights[0] + float(geoid) + ceiling)
    return np.stack([top, *rows, gusts, lifts, np.maximum(eddies, SMALLEST_EDDY)], axis=1)


def weather_texts(
    moments: Sequence[Seconds], places: Values, geoids: Values, load: Callable[[str], bytes]
) -> tuple[str, ...]:
    """Write down the weather over some places as `read_weather` reads it.

    Each hour takes a download of about 400 MB, no matter how many places there are.

    Args:
        moments: Full hours, in UTC since 1970, rising.
        places: The latitude and longitude of each place in degrees, one row for each.
        geoids: How high the sea would stand there above the ellipsoid, in meters.
        load: Reads a file from the network.

    Returns:
        One text for each place. It reaches up to the height where the pressure is 300 hPa, about
        9 km.

    Raises:
        OSError: If a file cannot be read.
        ValueError: If a moment is no full hour.
    """
    columns = []
    for moment in moments:
        profiles = np.stack([era5_numbers(name, moment, places, load) for name in PROFILES])
        flats = {name: era5_numbers(name, moment, places, load)[0] for name in SURFACES}
        columns.append(
            [
                _column(
                    profiles[..., one],
                    {name: float(numbers[one]) for name, numbers in flats.items()},
                    Meters(float(geoids[one])),
                )
                for one in range(len(places))
            ]
        )
    return tuple(_text(moments, list(each)) for each in zip(*columns, strict=True))


def _text(moments: Sequence[Seconds], columns: Sequence[Values]) -> str:
    """Write the levels that are above the ground and thick enough at every moment."""
    table = np.stack(columns)
    above = table[..., 1] - table[:, :1, 1]
    keeps = (above >= CLEARANCE).all(axis=0) & (table[..., 2] >= HIGHEST).all(axis=0)
    keeps[:2] = True
    lines = ["moment,ceiling,height,pressure,temperature,vapor,east,north,gust,lift,eddy"]
    for moment, rows in zip(moments, table[:, keeps].tolist(), strict=True):
        when = f"{float(moment):.0f}"
        lines += [",".join([when, *(f"{one:.6g}" for one in row)]) for row in rows]
    return "\n".join([*lines, ""])
