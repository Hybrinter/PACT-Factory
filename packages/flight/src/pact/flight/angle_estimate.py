"""Inverse-variance combination of one angle estimate with a single measurement.

Angles are stored and combined directly in radians without wrapping at a full turn.
"""

import math
from dataclasses import dataclass

from pact.flight.units import Radians


@dataclass(frozen=True)
class AngleEstimate:
    """An estimate or measurement of one unwrapped angle and its uncertainty.

    The angle does not wrap at a full turn, so values such as `7.0` and `-3.1` radians
    are kept unchanged and averaged on the real line.

    Attributes:
        angle: Most likely angle in radians. Must be finite; does not wrap at two pi.
        deviation: Standard deviation of the angle in radians. Must be finite and above zero.
    """

    angle: Radians
    deviation: Radians

    def __post_init__(self) -> None:
        """Validate that the stored angle is finite and the deviation is positive.

        Raises:
            ValueError: If `angle` is NaN or infinite, or if `deviation` is NaN,
                infinite, zero, or negative. The angle is checked first.
        """
        if not math.isfinite(float(self.angle)):
            raise ValueError("angle must be finite")
        if not math.isfinite(float(self.deviation)) or self.deviation <= Radians(0.0):
            raise ValueError("deviation must be finite and above zero")


def combine(estimate: AngleEstimate, measurement: AngleEstimate) -> AngleEstimate:
    """Merge an angle estimate with an independent measurement by inverse variance.

    Scales by the ratio of the smaller standard deviation to the larger one so that
    squaring extreme deviations does not underflow or overflow. The angle does not wrap
    at a full turn.

    Args:
        estimate: Prior estimate holding an unwrapped angle and positive deviation.
        measurement: Independent reading of the same unwrapped angle and its deviation.

    Returns:
        A new estimate with the inverse-variance weighted mean angle and its smaller
        combined standard deviation. Both input records remain unchanged.
    """
    small, large = (
        (estimate, measurement)
        if estimate.deviation <= measurement.deviation
        else (measurement, estimate)
    )
    ratio = small.deviation / large.deviation
    ratio_squared = ratio * ratio
    weight_sum = 1.0 + ratio_squared
    angle = (small.angle + ratio_squared * large.angle) / weight_sum
    deviation = small.deviation / math.sqrt(weight_sum)
    return AngleEstimate(angle=angle, deviation=deviation)
