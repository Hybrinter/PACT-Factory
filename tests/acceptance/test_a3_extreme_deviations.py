import json
import os
from fractions import Fraction
from itertools import product
from pathlib import Path

from pact.flight import angle_estimate
from pact.flight.units import Radians

LIMIT = 1e-14
ANGLE_1 = 1.0
ANGLE_2 = 2.0
DEVIATIONS = (1e-300, 1e-150, 1.0, 1e150, 1e300)


def largest_error(deviation_1: float, deviation_2: float) -> Fraction:
    result = angle_estimate.combine(
        angle_estimate.AngleEstimate(angle=Radians(ANGLE_1), deviation=Radians(deviation_1)),
        angle_estimate.AngleEstimate(angle=Radians(ANGLE_2), deviation=Radians(deviation_2)),
    )
    weight_1 = 1 / Fraction(deviation_1) ** 2
    weight_2 = 1 / Fraction(deviation_2) ** 2
    total = weight_1 + weight_2
    mean = (weight_1 * Fraction(ANGLE_1) + weight_2 * Fraction(ANGLE_2)) / total
    angle_error = abs(Fraction(float(result.angle)) / mean - 1)
    deviation = Fraction(float(result.deviation))
    deviation_error = abs(deviation * abs(deviation) * total - 1) / 2
    return max(angle_error, deviation_error)


def record(value: float) -> None:
    path = os.environ.get("FACTORY_EVIDENCE")
    if path:
        entry = {
            "row": "A3",
            "file": "tests/acceptance/test_a3_extreme_deviations.py",
            "name": "largest relative error",
            "value": value,
            "limit": LIMIT,
            "relation": "<=",
        }
        with Path(path).open("a", encoding="utf-8") as evidence:
            evidence.write(json.dumps(entry) + "\n")


def test_a3() -> None:
    errors = {pair: float(largest_error(*pair)) for pair in product(DEVIATIONS, repeat=2)}
    worst = max(errors, key=errors.__getitem__)
    record(errors[worst])
    assert errors[worst] <= LIMIT, worst
