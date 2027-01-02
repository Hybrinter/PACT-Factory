"""The air over one place through the hours: wind, warmth, moisture and eddies (SIM-016).

`pact-scenery weather` makes the records from ERA5, which knows the weather of every hour.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pact.common.contracts.units import Meters, Seconds

COLUMNS = 11
GRAVITY = 9.80665
DRY_AIR = 287.05
MIXED_POWER = 2 / 7
VAPOR_MASS = 0.622
ICE_POINT = 273.15
MAGNUS = (611.2, 17.67, 243.5)
SHIFTED_UP_TO = 5000.0
LARGEST_SHIFT = 3000.0

type Values = NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class WeatherColumn:
    """The air over one place at one moment, from the ground up. Every array has one value a level.

    Attributes:
        ceiling: Up to this height above the ellipsoid, the ground stirs the air.
        heights: In meters above the WGS84 ellipsoid, rising.
        pressures: In pascals.
        temperatures: In kelvins.
        vapors: The share of water vapor in the mass of the air.
        easts: How fast the air moves eastwards, in meters per second.
        norths: The same northwards.
        gusts: How much the wind typically differs from its mean to every side, in meters per
            second.
        lifts: The same upwards and downwards.
        eddies: The typical size of the eddies that carry most of this, in meters.
    """

    ceiling: Meters
    heights: Values
    pressures: Values
    temperatures: Values
    vapors: Values
    easts: Values
    norths: Values
    gusts: Values
    lifts: Values
    eddies: Values


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class WeatherRecord:
    """The air over one place at several moments.

    Attributes:
        moments: In true UTC, rising.
        numbers: For each moment and level the ceiling, and then the arrays of `WeatherColumn`.
    """

    moments: Values
    numbers: Values


def read_weather(text: str) -> WeatherRecord:
    """Read what `pact-scenery weather` wrote.

    Args:
        text: The contents of its file.

    Returns:
        All moments in it.

    Raises:
        ValueError: If a row is missing or damaged.
    """
    rows = np.array([line.split(",") for line in text.splitlines()[1:]], dtype=np.float64)
    moments = np.unique(rows[:, 0])
    return WeatherRecord(
        moments=moments, numbers=rows[:, 1:].reshape(len(moments), -1, COLUMNS - 1)
    )


def most_vapor(temperatures: Values, pressures: Values) -> Values:
    """Find how much vapor air can hold over water (Magnus formula).

    Args:
        temperatures: In kelvins.
        pressures: In pascals.

    Returns:
        Shares of the mass of the air. Where water would boil, all of it can be vapor.
    """
    scale, slope, offset = MAGNUS
    warmth = temperatures - ICE_POINT
    pushes = np.minimum(scale * np.exp(slope * warmth / (warmth + offset)), pressures)
    held: Values = VAPOR_MASS * pushes / (pressures - (1 - VAPOR_MASS) * pushes)
    return held


def air_column(record: WeatherRecord, moment: Seconds, ground: Meters) -> WeatherColumn:
    """Find the air at one moment. Between two moments of the record, it changes evenly.

    The ground of a weather model is smooth: it lies above real valleys and below real hills. So the
    air is moved up or down with the ground, and warms or cools as air does that changes its height.
    The higher it is, the less it moves, and from `SHIFTED_UP_TO` above the ground not at all. What
    vapor it can no longer hold on a hill has rained out or hangs there as fog, so it is left out.

    Args:
        record: Of this place.
        moment: In true UTC.
        ground: The real height of the ground there, above the ellipsoid.

    Returns:
        The air from the ground up.

    Raises:
        ValueError: If the record does not reach that far, or the real ground is more than 3 km
            above or below that of the model.
    """
    moments, at = record.moments, float(moment)
    if not moments[0] <= at <= moments[-1]:
        raise ValueError(f"the weather is known from {moments[0]} to {moments[-1]}, not at {at}")
    after = max(int(np.searchsorted(moments, at)), 1)
    share = (at - moments[after - 1]) / (moments[after] - moments[after - 1])
    now = (1 - share) * record.numbers[after - 1] + share * record.numbers[after]
    ceilings, heights, pressures, temperatures, vapors, easts, norths, gusts, lifts, eddies = now.T
    shift = float(ground) - float(heights[0])
    if abs(shift) > LARGEST_SHIFT:
        raise ValueError(f"the ground at {ground} m is {shift:.0f} m away from that of the weather")
    moved, lid = (
        shift * np.clip(1 - (one - heights[0]) / SHIFTED_UP_TO, 0, 1) for one in (heights, ceilings)
    )
    thinner = np.exp(-GRAVITY * moved / (DRY_AIR * temperatures))
    pressures, temperatures = pressures * thinner, temperatures * thinner**MIXED_POWER
    return WeatherColumn(
        ceiling=Meters(float(ceilings[0] + lid[0])),
        heights=heights + moved,
        pressures=pressures,
        temperatures=temperatures,
        vapors=np.minimum(vapors, most_vapor(temperatures, pressures)),
        easts=easts,
        norths=norths,
        gusts=gusts,
        lifts=lifts,
        eddies=eddies,
    )
