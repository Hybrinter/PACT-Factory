"""Unit and property tests for pact.flight.angle_estimate."""

import math
from dataclasses import FrozenInstanceError
from fractions import Fraction
from itertools import product

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pact.flight.angle_estimate import AngleEstimate, combine
from pact.flight.units import Radians

TOLERANCE = Fraction(1, 10**14)
EXTREME_DEVIATIONS = (1e-300, 1e-150, 1.0, 1e150, 1e300)


def magnitudes(lowest_power: int, highest_power: int) -> st.SearchStrategy[float]:
    return st.integers(lowest_power, highest_power - 1).flatmap(
        lambda power: st.floats(float(f"1e{power}"), float(f"1e{power + 1}"))
    )


def fraction_errors(first: AngleEstimate, second: AngleEstimate) -> tuple[Fraction, Fraction]:
    result = combine(first, second)
    angle_1 = Fraction(float(first.angle))
    angle_2 = Fraction(float(second.angle))
    weight_1 = 1 / Fraction(float(first.deviation)) ** 2
    weight_2 = 1 / Fraction(float(second.deviation)) ** 2
    total = weight_1 + weight_2
    exact_angle = (weight_1 * angle_1 + weight_2 * angle_2) / total
    scale = (weight_1 * abs(angle_1) + weight_2 * abs(angle_2)) / total
    angle_error = abs(Fraction(float(result.angle)) - exact_angle)
    scaled_angle_error = Fraction(angle_error != 0) if scale == 0 else angle_error / scale
    deviation = Fraction(float(result.deviation))
    deviation_error = abs(deviation * abs(deviation) * total - 1) / 2
    return scaled_angle_error, deviation_error


def test_combine_worked_example_and_symmetry() -> None:
    first = AngleEstimate(Radians(0.1), Radians(0.03))
    second = AngleEstimate(Radians(0.2), Radians(0.04))
    forward = combine(first, second)
    backward = combine(second, first)
    assert math.isclose(float(forward.angle), 0.136, rel_tol=1e-14)
    assert math.isclose(float(forward.deviation), 0.024, rel_tol=1e-14)
    assert math.isclose(float(backward.angle), 0.136, rel_tol=1e-14)
    assert math.isclose(float(backward.deviation), 0.024, rel_tol=1e-14)
    assert first == AngleEstimate(angle=Radians(0.1), deviation=Radians(0.03))
    assert second == AngleEstimate(angle=Radians(0.2), deviation=Radians(0.04))


def test_combine_does_not_wrap_angles() -> None:
    opposite = combine(
        AngleEstimate(Radians(3.1), Radians(0.1)),
        AngleEstimate(Radians(-3.1), Radians(0.1)),
    )
    beyond_turn = combine(
        AngleEstimate(Radians(7.0), Radians(0.1)),
        AngleEstimate(Radians(9.0), Radians(0.1)),
    )
    assert math.isclose(float(opposite.angle), 0.0, abs_tol=1e-14)
    assert math.isclose(float(beyond_turn.angle), 8.0, abs_tol=1e-14)
    assert math.isclose(float(opposite.deviation), 0.1 / math.sqrt(2.0), rel_tol=1e-14)


def test_angle_estimate_stores_fields_unchanged_and_is_frozen() -> None:
    estimate = AngleEstimate(Radians(-12.5), Radians(0.25))
    assert estimate.angle == Radians(-12.5)
    assert estimate.deviation == Radians(0.25)
    field_name = "angle"
    with pytest.raises(FrozenInstanceError):
        setattr(estimate, field_name, Radians(1.0))


@pytest.mark.parametrize("bad_angle", [math.nan, math.inf, -math.inf])
def test_angle_estimate_rejects_non_finite_angle(bad_angle: float) -> None:
    with pytest.raises(ValueError, match=r"^angle must be finite$"):
        AngleEstimate(Radians(bad_angle), Radians(0.1))


@pytest.mark.parametrize("bad_angle", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("bad_deviation", [math.nan, math.inf, -math.inf, 0.0, -0.0, -1.0])
def test_angle_estimate_checks_angle_before_deviation(
    bad_angle: float, bad_deviation: float
) -> None:
    with pytest.raises(ValueError, match=r"^angle must be finite$"):
        AngleEstimate(Radians(bad_angle), Radians(bad_deviation))


@pytest.mark.parametrize("bad_deviation", [math.nan, math.inf, -math.inf, 0.0, -0.0, -1.0])
def test_angle_estimate_rejects_invalid_deviation(bad_deviation: float) -> None:
    with pytest.raises(ValueError, match=r"^deviation must be finite and above zero$"):
        AngleEstimate(Radians(0.5), Radians(bad_deviation))


@pytest.mark.parametrize(
    ("deviation_1", "deviation_2"),
    list(product(EXTREME_DEVIATIONS, repeat=2)),
)
def test_combine_matches_exact_fraction_for_extreme_deviations(
    deviation_1: float, deviation_2: float
) -> None:
    first = AngleEstimate(Radians(1.0), Radians(deviation_1))
    second = AngleEstimate(Radians(2.0), Radians(deviation_2))
    angle_error, deviation_error = fraction_errors(first, second)
    assert angle_error <= TOLERANCE
    assert deviation_error <= TOLERANCE


@settings(max_examples=200)
@given(
    angle_1=st.one_of(magnitudes(-9, 6), magnitudes(-9, 6).map(lambda x: -x), st.just(0.0)),
    deviation_1=magnitudes(-12, 12),
    angle_2=st.one_of(magnitudes(-9, 6), magnitudes(-9, 6).map(lambda x: -x), st.just(0.0)),
    deviation_2=magnitudes(-12, 12),
)
def test_combine_properties_against_exact_fractions(
    angle_1: float, deviation_1: float, angle_2: float, deviation_2: float
) -> None:
    first = AngleEstimate(Radians(angle_1), Radians(deviation_1))
    second = AngleEstimate(Radians(angle_2), Radians(deviation_2))
    result = combine(first, second)
    swapped = combine(second, first)
    angle_error, deviation_error = fraction_errors(first, second)
    assert angle_error <= TOLERANCE
    assert deviation_error <= TOLERANCE
    assert result == swapped
    assert result.deviation > Radians(0.0)
    assert result.deviation <= min(first.deviation, second.deviation)
    low, high = sorted((angle_1, angle_2))
    margin = 1e-14 * max(abs(low), abs(high))
    assert low - margin <= float(result.angle) <= high + margin


@given(
    angle=st.floats(allow_nan=True, allow_infinity=True),
    deviation=st.floats(allow_nan=True, allow_infinity=True),
)
def test_angle_estimate_validation_matches_domain(angle: float, deviation: float) -> None:
    if not math.isfinite(angle):
        with pytest.raises(ValueError, match=r"^angle must be finite$"):
            AngleEstimate(Radians(angle), Radians(deviation))
    elif not math.isfinite(deviation) or deviation <= 0.0:
        with pytest.raises(ValueError, match=r"^deviation must be finite and above zero$"):
            AngleEstimate(Radians(angle), Radians(deviation))
    else:
        estimate = AngleEstimate(Radians(angle), Radians(deviation))
        assert estimate.angle == Radians(angle)
        assert estimate.deviation == Radians(deviation)
