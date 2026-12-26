"""Unit tests for pact.common.contracts.units."""

import json
import math

from hypothesis import given
from hypothesis import strategies as st

from pact.common.contracts import units

FINITE = st.floats(-1e6, 1e6)


@given(FINITE)
def test_a_unit_is_a_plain_float_when_run(number: float) -> None:
    quantities = [
        units.Seconds(number),
        units.Pixels(number),
        units.Degrees(number),
        units.Radians(number),
        units.RadiansPerSecond(number),
        units.Meters(number),
        units.MetersPerSecond(number),
        units.Celsius(number),
    ]
    assert json.dumps(quantities) == json.dumps([number] * len(quantities))


@given(FINITE, st.floats(0.001, 1000.0))
def test_rates_and_times_combine(number: float, duration: float) -> None:
    elapsed = units.Seconds(duration)
    turned = units.RadiansPerSecond(number) * elapsed
    moved = units.MetersPerSecond(number) * elapsed
    assert math.isclose(turned / elapsed, number, abs_tol=1e-9)
    assert math.isclose(moved / elapsed, number, abs_tol=1e-9)
