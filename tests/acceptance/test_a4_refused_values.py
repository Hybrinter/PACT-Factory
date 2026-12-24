import json
import math
import os
from pathlib import Path

from pact.flight import angle_estimate
from pact.flight.units import Radians

CASES = (
    (math.nan, 0.1, "angle"),
    (math.inf, 0.1, "angle"),
    (-math.inf, 0.1, "angle"),
    (0.5, math.nan, "deviation"),
    (0.5, math.inf, "deviation"),
    (0.5, -math.inf, "deviation"),
    (0.5, 0.0, "deviation"),
    (0.5, -0.0, "deviation"),
    (0.5, -1.0, "deviation"),
)


def is_refused(angle: float, deviation: float, named: str) -> bool:
    try:
        angle_estimate.AngleEstimate(angle=Radians(angle), deviation=Radians(deviation))
    except ValueError as error:
        return named in str(error)
    return False


def record(value: int) -> None:
    path = os.environ.get("FACTORY_EVIDENCE")
    if path:
        entry = {
            "row": "A4",
            "file": "tests/acceptance/test_a4_refused_values.py",
            "name": "cases refused with a ValueError that names the field",
            "value": value,
            "limit": len(CASES),
            "relation": "==",
        }
        with Path(path).open("a", encoding="utf-8") as evidence:
            evidence.write(json.dumps(entry) + "\n")


def test_a4() -> None:
    accepted = [case for case in CASES if not is_refused(*case)]
    record(len(CASES) - len(accepted))
    assert accepted == []
