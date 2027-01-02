"""Bell curves on a plane, and their sum at many points at once (SIM-016).

Seen from one direction, a puff of smoke is such a curve: how much of it a line of sight crosses
falls off to every side. The plane is the image, or one across the sunlight for the shadow.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

REACH = 4.0
LEAST_TILE = 1e-9
POINTS_IN_TILE = 576

type Values = NDArray[np.float64]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Blots:
    """Bell curves on a plane. The first axis is the curve.

    Attributes:
        centers: Where each of them is highest, along both axes of the plane.
        shapes: The covariance of each.
        amounts: What each of them adds up to over the whole plane, in one or more columns.
    """

    centers: Values
    shapes: Values
    amounts: Values


def merged(blots: Blots, several: int) -> Blots:
    """Replace neighbors in the list by one curve that holds as much and is as wide as they are.

    Args:
        blots: The curves. Those that follow each other should lie close together.
        several: How many become one.

    Returns:
        Fewer curves. Curves without any amount leave no trace.
    """
    starts = np.arange(0, len(blots.centers), several)
    total = blots.amounts.sum(axis=1)
    sums = np.maximum(np.add.reduceat(total, starts), np.finfo(np.float64).tiny)
    shares = total / np.repeat(sums, several)[: len(total)]
    centers = np.add.reduceat(shares[:, None] * blots.centers, starts)
    away = blots.centers - np.repeat(centers, several, axis=0)[: len(total)]
    shapes = blots.shapes + away[:, :, None] * away[:, None, :]
    return Blots(
        centers=centers,
        shapes=np.add.reduceat(shares[:, None, None] * shapes, starts),
        amounts=np.add.reduceat(blots.amounts, starts),
    )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Curves:
    """The same curves, ready to be computed: half their inverse shapes, their heights and reach."""

    centers: Values
    bends: Values
    peaks: Values
    reaches: Values


def together(several: Sequence[Blots]) -> Blots:
    """Put the curves of several plumes on one plane.

    Args:
        several: At least one, all with the same columns of amounts.

    Returns:
        All curves, in the same order.
    """
    return Blots(
        centers=np.concatenate([one.centers for one in several]),
        shapes=np.concatenate([one.shapes for one in several]),
        amounts=np.concatenate([one.amounts for one in several]),
    )


def _curves(blots: Blots) -> _Curves:
    """Invert the shapes, and find how high and how wide each curve is."""
    first, both, second = (blots.shapes[:, one, two] for one, two in ((0, 0), (0, 1), (1, 1)))
    area = first * second - both**2
    return _Curves(
        centers=blots.centers,
        bends=np.stack([second, -2 * both, first], axis=-1) / (2 * area[:, None]),
        peaks=blots.amounts / (2 * np.pi * np.sqrt(area))[:, None],
        reaches=REACH * np.sqrt(np.stack([first, second], axis=-1)),
    )


def _near(curves: _Curves, low: Values, high: Values) -> _Curves:
    """Keep the curves that reach into the rectangle between two corners."""
    gaps = np.maximum(low - curves.centers, curves.centers - high)
    near = np.flatnonzero(
        (gaps[:, 0] <= curves.reaches[:, 0]) & (gaps[:, 1] <= curves.reaches[:, 1])
    )
    return _Curves(
        centers=curves.centers[near],
        bends=curves.bends[near],
        peaks=curves.peaks[near],
        reaches=curves.reaches[near],
    )


def _corners(points: Values) -> tuple[Values, Values]:
    """Find the smallest rectangle around some points."""
    down, across = points.T
    return np.array([down.min(), across.min()]), np.array([down.max(), across.max()])


def _tiles(points: Values, low: Values, high: Values) -> list[NDArray[np.int64]]:
    """Sort the points between two corners into small squares."""
    down, across = points.T
    inside = np.flatnonzero(
        (down >= low[0]) & (down <= high[0]) & (across >= low[1]) & (across <= high[1])
    )
    if not inside.size:
        return []
    some = points[inside]
    corner, end = _corners(some)
    longest = float((end - corner).max())
    side = np.sqrt(max(float(np.prod(end - corner)), longest**2 / len(some)))
    steps = (some - corner) / max(side * np.sqrt(POINTS_IN_TILE / len(some)), LEAST_TILE)
    first, second = steps.astype(np.int64).T
    keys = first * (second.max() + 1) + second
    order = np.argsort(keys, kind="stable")
    return np.split(inside[order], np.flatnonzero(np.diff(keys[order])) + 1)


def heights_of(blots: Blots, points: Values) -> NDArray[np.float32]:
    """Add up all curves at some points.

    Args:
        blots: The curves. Each counts as far as `REACH` standard deviations.
        points: Where, along both axes of the plane, one row for each point.

    Returns:
        One row for each point and one column for each of `amounts`. Exactly 0 beyond all curves.
    """
    total = np.zeros((len(points), blots.amounts.shape[1]), dtype=np.float32)
    curves = _near(_curves(blots), *_corners(points))
    if not len(curves.centers):
        return total
    lows, highs = curves.centers - curves.reaches, curves.centers + curves.reaches
    for tile in _tiles(points, lows.min(axis=0), highs.max(axis=0)):
        some = points[tile]
        low, high = _corners(some)
        here = _near(curves, low, high)
        middle = (low + high) / 2
        down, across = (some - middle).T
        powers = np.array(
            [down * down, down * across, across * across, down, across, np.ones_like(down)]
        )
        away, aside = (here.centers - middle).T
        first, both, second = here.bends.T
        factors = -np.array(
            [
                first,
                both,
                second,
                -2 * first * away - both * aside,
                -2 * second * aside - both * away,
                first * away**2 + both * away * aside + second * aside**2,
            ]
        )
        shares = np.exp(powers.T.astype(np.float32) @ factors.astype(np.float32))
        total[tile] = shares @ here.peaks.astype(np.float32)
    return total
