"""What smoke, dust and steam do to the light of one view, ready for many pixels (SIM-004).

Each line of sight sees a plume as an even layer that it crosses in the same depth. Particles of
several kinds share the layer, and each kind counts by its share of the depth. So light does not
leave through the sides of a plume, and no side of it is darker.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pact.bench.world.air import NARROW_BANDS, SkyAngles
from pact.bench.world.layers import LOWEST, Particles, layer_light, layer_tables
from pact.bench.world.smooth import blended
from pact.common.contracts.images import Band

THIN = 0.05
STEPS = np.linspace(0, np.log1p(64 / THIN), 64)

type Values = NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Veils:
    """What plumes do to light in one view. The tables have the axes kind, band, depth, row, column.

    Attributes:
        rows: Of the nodes in the image.
        columns: Of the nodes in the image.
        strengths: How much of a depth at 550 nm counts. Axes: kind and narrow band.
        reflections: How bright a plume looks in the sunlight, as a share of what a white surface in
            its place would reflect.
        glows: The share of light from below that it scatters towards the station.
        returns: The share of light from every side that it sends back.
        shades: The share of sunlight that it scatters to the ground.
    """

    rows: Values
    columns: Values
    strengths: Values
    reflections: Values
    glows: Values
    returns: Values
    shades: Values

    def read(self, table: Values, pixels: Values, depths: NDArray[np.float32]) -> Values:
        """Read one of the tables.

        Args:
            table: This one.
            pixels: Row and column, one row for each pixel.
            depths: Along the line of sight, or for `shades` along the sunlight, at 550 nm. One row
                for each pixel, and one column for each kind.

        Returns:
            Shares for each pixel and narrow band.
        """
        total = depths.sum(axis=1, dtype=np.float64)
        steps = np.log1p(total / THIN)
        some = np.flatnonzero(depths.any(axis=0))
        known = blended(
            table[some], (STEPS, self.rows, self.columns), (steps, pixels[:, 0], pixels[:, 1])
        )
        weights = depths[:, some] / np.maximum(total, np.finfo(np.float64).tiny)[:, None]
        mixed: Values = np.einsum("nk,kbn->nb", weights, known)
        return mixed

    def straight(self, depths: NDArray[np.float32]) -> Values:
        """Find which share of light crosses plumes without being scattered.

        Args:
            depths: As for `read`.

        Returns:
            Shares for each pixel and narrow band.
        """
        return np.exp(-depths.astype(np.float64) @ self.strengths)


def veils_over(band: Band, angles: SkyAngles, rows: Values, columns: Values) -> Veils:
    """Work out what every kind of particles does in one view.

    Args:
        band: The camera in question, which decides the narrow bands.
        angles: Where Sun and station stand at the nodes, row after row.
        rows: Of the nodes, rising.
        columns: The same.

    Returns:
        Tables for depths up to 64. Deeper plumes count as that deep.
    """
    first = 0 if band is Band.VISIBLE else len(NARROW_BANDS[Band.VISIBLE])
    bands = slice(first, first + len(NARROW_BANDS[band]))
    slants = THIN * np.expm1(STEPS)
    across = SkyAngles(
        zeniths=np.tile(angles.zeniths, len(slants)),
        views=np.tile(angles.views, len(slants)),
        azimuths=np.tile(angles.azimuths, len(slants)),
    )
    seen, sunny = (
        np.outer(slants, np.cos(np.radians(np.minimum(one, LOWEST)))).ravel()
        for one in (angles.views, angles.zeniths)
    )
    found = []
    for table in map(layer_tables().__getitem__, Particles):
        light, shadow = (layer_light(table, band, across, depths) for depths in (seen, sunny))
        found.append(
            (
                light.reflections,
                light.totals - light.directs,
                light.returns,
                shadow.sun_totals - shadow.sun_directs,
            )
        )
    shape = len(Particles), 4, len(STEPS), len(rows), len(columns), len(NARROW_BANDS[band])
    tables = np.moveaxis(np.array(found).reshape(shape), (1, -1), (0, 2))
    return Veils(
        rows=rows,
        columns=columns,
        strengths=np.array([layer_tables()[kind].strengths[bands] for kind in Particles]),
        reflections=tables[0],
        glows=tables[1],
        returns=tables[2],
        shades=tables[3],
    )
