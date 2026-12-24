"""What the rest of the software relies on: units disappear when the program runs."""

import pytest

from pact.flight import units

UNITS = [
    units.Degrees,
    units.Meters,
    units.MetersPerSecond,
    units.Pixels,
    units.Radians,
    units.RadiansPerSecond,
    units.Seconds,
]


@pytest.mark.parametrize("unit", UNITS)
@pytest.mark.parametrize("number", [0.0, -2.5, 1e300])
def test_a_quantity_is_the_plain_number_it_was_made_from(unit: type, number: float) -> None:
    quantity = unit(number)
    assert type(quantity) is float
    assert quantity == number
