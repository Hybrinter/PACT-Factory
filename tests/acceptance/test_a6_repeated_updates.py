import json
import os
from fractions import Fraction
from functools import reduce
from pathlib import Path

from pact.flight import angle_estimate
from pact.flight.units import Radians

LIMIT = 1e-12
START = (0.5, 1e-3)
MEASUREMENTS = tuple(
    (3.0 - 6.0 * (61 * index % 101) / 100, 10.0 ** (-6.0 * (37 * index % 100) / 99))
    for index in range(1, 101)
)


def estimate(values: tuple[float, float]) -> angle_estimate.AngleEstimate:
    angle, deviation = values
    return angle_estimate.AngleEstimate(angle=Radians(angle), deviation=Radians(deviation))


def errors_after(measurements: tuple[tuple[float, float], ...]) -> tuple[float, float]:
    result = reduce(angle_estimate.combine, map(estimate, measurements), estimate(START))
    exact = [(Fraction(angle), Fraction(deviation)) for angle, deviation in (START, *measurements)]
    total = sum((1 / deviation**2 for _, deviation in exact), Fraction(0))
    mean = sum((angle / deviation**2 for angle, deviation in exact), Fraction(0)) / total
    angle_error = abs(Fraction(float(result.angle)) - mean)
    deviation = Fraction(float(result.deviation))
    deviation_error = abs(deviation * abs(deviation) * total - 1) / 2
    return float(angle_error), float(deviation_error)


def record(value: float) -> None:
    path = os.environ.get("FACTORY_EVIDENCE")
    if path:
        entry = {
            "row": "A6",
            "file": "tests/acceptance/test_a6_repeated_updates.py",
            "name": "largest of absolute angle error in rad and relative deviation error",
            "value": value,
            "limit": LIMIT,
            "relation": "<=",
        }
        with Path(path).open("a", encoding="utf-8") as evidence:
            evidence.write(json.dumps(entry) + "\n")


def test_a6() -> None:
    errors = [*errors_after(MEASUREMENTS), *errors_after(MEASUREMENTS[::-1])]
    largest = max(errors)
    record(largest)
    assert largest <= LIMIT, errors
