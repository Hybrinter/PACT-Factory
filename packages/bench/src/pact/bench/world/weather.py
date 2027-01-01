"""The air over one place through the hours: wind, warmth, moisture and eddies (SIM-016).

`pact-scenery weather` makes the records from ERA5, which knows the weather of every hour.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pact.common.contracts.units import Meters, Seconds

COLUMNS = 11

type Values = NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class AirColumn:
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
        numbers: For each moment and level the ceiling, and then the arrays of `AirColumn`.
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


def air_column(record: WeatherRecord, moment: Seconds) -> AirColumn:
    """Find the air at one moment. Between two moments of the record, it changes evenly.

    Args:
        record: Of this place.
        moment: In true UTC.

    Returns:
        The air from the ground up.

    Raises:
        ValueError: If the record does not reach that far.
    """
    moments, at = record.moments, float(moment)
    if not moments[0] <= at <= moments[-1]:
        raise ValueError(f"the weather is known from {moments[0]} to {moments[-1]}, not at {at}")
    after = max(int(np.searchsorted(moments, at)), 1)
    share = (at - moments[after - 1]) / (moments[after] - moments[after - 1])
    now = (1 - share) * record.numbers[after - 1] + share * record.numbers[after]
    ceilings, heights, pressures, temperatures, vapors, easts, norths, gusts, lifts, eddies = now.T
    return AirColumn(
        ceiling=Meters(float(ceilings[0])),
        heights=heights,
        pressures=pressures,
        temperatures=temperatures,
        vapors=vapors,
        easts=easts,
        norths=norths,
        gusts=gusts,
        lifts=lifts,
        eddies=eddies,
    )
