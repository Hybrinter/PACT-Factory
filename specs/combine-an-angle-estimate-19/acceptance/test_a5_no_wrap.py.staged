import json
import os
from pathlib import Path

from pact.flight import angle_estimate
from pact.flight.units import Radians

LIMIT = 1e-13
DEVIATION = Radians(0.1)
CASES = ((3.1, -3.1, 0.0), (7.0, 9.0, 8.0))


def absolute_error(angle_1: float, angle_2: float, expected: float) -> float:
    result = angle_estimate.combine(
        angle_estimate.AngleEstimate(angle=Radians(angle_1), deviation=DEVIATION),
        angle_estimate.AngleEstimate(angle=Radians(angle_2), deviation=DEVIATION),
    )
    return abs(float(result.angle) - expected)


def record(value: float) -> None:
    path = os.environ.get("FACTORY_EVIDENCE")
    if path:
        entry = {
            "row": "A5",
            "file": "tests/acceptance/test_a5_no_wrap.py",
            "name": "largest absolute angle error in rad",
            "value": value,
            "limit": LIMIT,
            "relation": "<=",
        }
        with Path(path).open("a", encoding="utf-8") as evidence:
            evidence.write(json.dumps(entry) + "\n")


def test_a5() -> None:
    errors = [absolute_error(*case) for case in CASES]
    largest = max(errors)
    record(largest)
    assert largest <= LIMIT, errors
