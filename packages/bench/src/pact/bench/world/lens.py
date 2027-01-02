"""What a lens and a moving camera do to the light of a scene: they spread it (SIM-004)."""

import math

import numpy as np
from numpy.typing import NDArray

from pact.common.contracts.units import Pixels, Unitless

STEPS = 16
WIDE = 3.5
LEAST_SHARE = 1e-4

type Values = NDArray[np.float64]
type Image = NDArray[np.float32]


def _caught(places: Values, blur: Unitless) -> Values:
    """Find which share of a blurred point falls on a pixel that lies so many pixels away."""
    scale = blur * math.sqrt(2)
    edges = [[math.erf((place + side) / scale) for side in (-0.5, 0.5)] for place in places.ravel()]
    shares: Values = np.diff(np.array(edges), axis=1).reshape(places.shape) / 2
    return shares


def spread_of(blur: Pixels, smear: tuple[Pixels, Pixels]) -> Values:
    """Find from where the light in one pixel comes.

    Args:
        blur: One standard deviation of the spot that the lens makes of a point. From 0.45 on, one
            sample of light in the middle of each pixel is enough.
        smear: How far the image moves down and to the right during the exposure.

    Returns:
        The share of each pixel around it, which add up to 1. The pixel itself is in the middle. It
        also counts that a pixel is a square and not a point.
    """
    moved = (np.arange(STEPS) + 0.5) / STEPS - 0.5
    sides = []
    for one in smear:
        reach = math.ceil(WIDE * float(blur) + abs(float(one)) / 2)
        places = np.arange(-reach, reach + 1)[:, None] - moved * float(one)
        sides.append(_caught(places, float(blur)))
    shares: Values = sides[0] @ sides[1].T
    return shares / shares.sum()


def _summed(image: Image, weights: Values, axis: int) -> Image:
    """Add up neighbors along one axis. Beyond the edge, the last pixel goes on."""
    reach = len(weights) // 2
    wide = np.moveaxis(image, axis, 0)
    wide = np.concatenate([wide[:1]] * reach + [wide] + [wide[-1:]] * reach)
    total = np.zeros((image.shape[axis], *wide.shape[1:]), dtype=np.float32)
    for first, weight in enumerate(weights.astype(np.float32)):
        total += weight * wide[first : first + len(total)]
    return np.moveaxis(total, 0, axis)


def spread(light: Image, shares: Values) -> Image:
    """Let every pixel gather light from around it.

    Args:
        light: By row, column and narrow band.
        shares: From `spread_of`.

    Returns:
        The same shape.
    """
    down, strengths, across = np.linalg.svd(shares)
    total = np.zeros_like(light)
    for one in np.flatnonzero(strengths > LEAST_SHARE * strengths[0]):
        total += _summed(_summed(light, strengths[one] * down[:, one], 0), across[one], 1)
    return total
