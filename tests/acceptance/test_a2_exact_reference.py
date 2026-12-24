import json
import os
from fractions import Fraction
from itertools import product
from pathlib import Path
from typing import NamedTuple

from hypothesis import HealthCheck, given, seed, settings
from hypothesis import strategies as st

from pact.flight import angle_estimate
from pact.flight.units import Radians

FILE = "tests/acceptance/test_a2_exact_reference.py"
TOLERANCE = Fraction(1, 10**14)
TABLE_DEVIATIONS = (1e-12, 1e-6, 1.0, 1e6, 1e12)
TABLE_ANGLES = (0.0, 1e-9, -1e-9, -0.7, 2.5, -1e6, 1e6)
FEWEST_GENERATED_CASES = 500


class Case(NamedTuple):
    angle_1: float
    deviation_1: float
    angle_2: float
    deviation_2: float


class Comparison(NamedTuple):
    case: Case
    absolute_angle_error: Fraction
    weighted_mean_of_absolute_angles: Fraction
    relative_deviation_error: Fraction

    def angle_error_over_weighted_mean_of_absolute_angles(self) -> Fraction:
        if self.weighted_mean_of_absolute_angles == 0:
            return Fraction(self.absolute_angle_error != 0)
        return self.absolute_angle_error / self.weighted_mean_of_absolute_angles


def compare_with_fractions(case: Case) -> Comparison:
    result = angle_estimate.combine(
        angle_estimate.AngleEstimate(
            angle=Radians(case.angle_1), deviation=Radians(case.deviation_1)
        ),
        angle_estimate.AngleEstimate(
            angle=Radians(case.angle_2), deviation=Radians(case.deviation_2)
        ),
    )
    angle_1, angle_2 = Fraction(case.angle_1), Fraction(case.angle_2)
    weight_1 = 1 / Fraction(case.deviation_1) ** 2
    weight_2 = 1 / Fraction(case.deviation_2) ** 2
    total_weight = weight_1 + weight_2
    exact_angle = (weight_1 * angle_1 + weight_2 * angle_2) / total_weight
    deviation = Fraction(float(result.deviation))
    squared_deviation_over_exact_square = deviation**2 * total_weight
    return Comparison(
        case=case,
        absolute_angle_error=abs(Fraction(float(result.angle)) - exact_angle),
        weighted_mean_of_absolute_angles=(weight_1 * abs(angle_1) + weight_2 * abs(angle_2))
        / total_weight,
        relative_deviation_error=abs(squared_deviation_over_exact_square - 1) / 2
        if deviation > 0
        else Fraction(1),
    )


def magnitudes(lowest_power: int, highest_power: int) -> st.SearchStrategy[float]:
    return st.integers(lowest_power, highest_power - 1).flatmap(
        lambda power: st.floats(float(f"1e{power}"), float(f"1e{power + 1}"))
    )


def generate_distinct_cases() -> list[Case]:
    cases: set[Case] = set()
    deviations = magnitudes(-12, 12)
    angles = st.one_of(
        magnitudes(-9, 6),
        magnitudes(-9, 6).map(lambda size: -size),
        st.just(0.0),
    )

    @seed(os.environ.get("FACTORY_SEED", "0"))
    @settings(
        max_examples=2 * FEWEST_GENERATED_CASES,
        database=None,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    @given(st.builds(Case, angles, deviations, angles, deviations))
    def collect(case: Case) -> None:
        cases.add(case)

    collect()
    return sorted(cases)


def record(name: str, value: float, limit: float, relation: str) -> None:
    path = os.environ.get("FACTORY_EVIDENCE")
    if path:
        entry = {
            "row": "A2",
            "file": FILE,
            "name": name,
            "value": value,
            "limit": limit,
            "relation": relation,
        }
        with Path(path).open("a", encoding="utf-8") as evidence:
            evidence.write(json.dumps(entry) + "\n")


def assert_scaled_errors_within_tolerance(label: str, cases: list[Case]) -> None:
    comparisons = [compare_with_fractions(case) for case in cases]
    record(
        f"{label}: largest angle error divided by the weighted mean of the absolute angles",
        float(max(c.angle_error_over_weighted_mean_of_absolute_angles() for c in comparisons)),
        float(TOLERANCE),
        "<=",
    )
    record(
        f"{label}: largest deviation error divided by the exact deviation",
        float(max(c.relative_deviation_error for c in comparisons)),
        float(TOLERANCE),
        "<=",
    )
    for comparison in comparisons:
        assert (
            comparison.absolute_angle_error
            <= TOLERANCE * comparison.weighted_mean_of_absolute_angles
        ), comparison.case
        assert comparison.relative_deviation_error <= TOLERANCE, comparison.case


def test_a2_table() -> None:
    deviation_pairs = list(product(TABLE_DEVIATIONS, repeat=2))
    record("ordered deviation pairs", len(deviation_pairs), 25, "==")
    assert len(deviation_pairs) == 25
    assert_scaled_errors_within_tolerance(
        "table",
        [
            Case(angle_1, deviation_1, angle_2, deviation_2)
            for deviation_1, deviation_2 in deviation_pairs
            for angle_1, angle_2 in product(TABLE_ANGLES, repeat=2)
        ],
    )


def test_a2_generated() -> None:
    cases = generate_distinct_cases()
    record("distinct generated cases", len(cases), FEWEST_GENERATED_CASES, ">=")
    assert len(cases) >= FEWEST_GENERATED_CASES
    assert_scaled_errors_within_tolerance("generated", cases)
