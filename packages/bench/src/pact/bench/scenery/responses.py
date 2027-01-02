"""Writes how the sensors of both cameras answer to the narrow bands of light (SIM-004)."""

import numpy as np
from numpy.typing import NDArray

from pact.bench.scenery.tables import Edges, Sunlight

NANOMETERS = 1e9
JOULE_NANOMETERS = 1.98644586e-16

type Values = NDArray[np.float64]


def read_efficiencies(text: str) -> dict[str, Values]:
    """Read which share of light becomes electrons, at some wavelengths.

    Args:
        text: The contents of `efficiencies.csv`.

    Returns:
        For each kind of pixel, two rows: wavelengths in nanometers, and the shares there.

    Raises:
        ValueError: If a row is missing or damaged.
    """
    rows = [line.split(",") for line in text.splitlines()[1:]]
    return {
        name: np.array([row[1:] for row in rows if row[0] == name], dtype=np.float64).T
        for name in dict.fromkeys(row[0] for row in rows)
    }


def _response(curve: Values, bands: tuple[Edges, ...], sunlight: Sunlight) -> Values:
    """Add up what each band frees if it is lit by plain sunlight. The last ones reach further."""
    waves = np.arange(curve[0, 0], curve[0, -1]) + 0.5
    light = sunlight(waves)
    freed = np.interp(waves, *curve) * waves / JOULE_NANOMETERS * light / 1000
    inner = [NANOMETERS * float(last) for _, last in bands[:-1]]
    parts = np.searchsorted(inner, waves, side="right")
    found = []
    for number, (first, last) in enumerate(bands):
        known = (waves > NANOMETERS * float(first)) & (waves < NANOMETERS * float(last))
        found.append(float(freed[parts == number].sum() / light[known].mean()))
    return np.array(found)


def response_table(
    efficiencies: dict[str, Values],
    colors: tuple[Edges, ...],
    infrared: tuple[Edges, ...],
    sunlight: Sunlight,
) -> str:
    """Find how many electrons each narrow band frees in each kind of pixel.

    The scenes know only the mean light of each band. Within it, the light is taken to be that of a
    surface that is equally bright at all wavelengths. What a sensor sees beyond the first and the
    last band counts as part of these.

    Args:
        efficiencies: From `read_efficiencies`. The pixels called `infrared` see `infrared`, and all
            others see `colors`.
        colors: The narrow bands of the color camera, from short to long waves.
        infrared: Those of the other one.
        sunlight: Gives the spectrum of the Sun at some nanometers.

    Returns:
        A table with one row for each kind of pixel: electrons per joule and micrometer.
    """
    most = max(len(colors), len(infrared))
    lines = ["pixel," + ",".join(f"band{number + 1}" for number in range(most))]
    for name, curve in efficiencies.items():
        bands = infrared if name == "infrared" else colors
        numbers = [f"{one:.5g}" for one in _response(curve, bands, sunlight)]
        lines.append(",".join([name, *numbers, *[""] * (most - len(numbers))]))
    return "\n".join(lines) + "\n"
