import json
import os
from pathlib import Path

from pact.flight import angle_estimate
from pact.flight.units import Radians

LIMIT = 1e-14


def relative_error(actual: Radians, expected: float) -> float:
    return abs(float(actual) - expected) / expected


def record(value: float) -> None:
    path = os.environ.get("FACTORY_EVIDENCE")
    if path:
        entry = {
            "row": "A1",
            "file": "tests/acceptance/test_a1_worked_example.py",
            "name": "largest relative error",
            "value": value,
            "limit": LIMIT,
            "relation": "<=",
        }
        with Path(path).open("a", encoding="utf-8") as evidence:
            evidence.write(json.dumps(entry) + "\n")


def test_a1() -> None:
    first = angle_estimate.AngleEstimate(angle=Radians(0.1), deviation=Radians(0.03))
    second = angle_estimate.AngleEstimate(angle=Radians(0.2), deviation=Radians(0.04))
    results = [angle_estimate.combine(first, second), angle_estimate.combine(second, first)]
    errors = [
        error
        for result in results
        for error in (relative_error(result.angle, 0.136), relative_error(result.deviation, 0.024))
    ]
    largest = max(errors)
    record(largest)
    assert largest <= LIMIT, errors
