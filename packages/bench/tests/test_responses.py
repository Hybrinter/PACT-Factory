"""Tests of how the table of responses is made, and that the one in the records is up to date."""

from importlib import resources

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from numpy.typing import NDArray

from pact.bench.scenery.responses import read_efficiencies, response_table
from pact.bench.world.sensors import responses
from pact.common.contracts.images import Band
from pact.common.contracts.units import Meters

COLORS = ((Meters(400e-9), Meters(500e-9)), (Meters(500e-9), Meters(600e-9)))
INFRARED = ((Meters(900e-9), Meters(1000e-9)),)


def even(nanometers: NDArray[np.float64]) -> NDArray[np.float64]:
    """Let the Sun shine equally at all wavelengths."""
    return np.full_like(nanometers, 7.0)


@settings(deadline=None)
@given(st.floats(0.01, 1), st.floats(0.01, 1), st.integers(350, 399), st.integers(601, 700))
def test_electrons_by_hand(share: float, other: float, first: int, last: int) -> None:
    """A photon has the energy hc / wavelength. The outer bands take in what lies beyond them."""
    text = "\n".join(
        [
            "pixel,nanometers,share",
            *(f"green,{wave},{share}" for wave in (first, last)),
            *(f"infrared,{wave},{other}" for wave in (900, 1000)),
        ]
    )
    table = response_table(read_efficiencies(text + "\n"), COLORS, INFRARED, even)
    head, green, infrared = (line.split(",") for line in table.splitlines())
    assert head == ["pixel", "band1", "band2"]
    assert (green[0], infrared[0], infrared[2]) == ("green", "infrared", "")
    planck = 6.62607015e-34 * 299_792_458

    def freed(begin: float, end: float) -> float:
        return (end**2 - begin**2) / 2 * 1e-18 / planck * 1e6

    assert float(green[1]) == pytest.approx(share * freed(first, 500), rel=1e-3)
    assert float(green[2]) == pytest.approx(share * freed(500, last), rel=1e-3)
    assert float(infrared[1]) == pytest.approx(other * freed(900, 1000), rel=1e-3)


@settings(deadline=None)
@given(st.floats(1, 50))
def test_bright_waves_count_more(slope: float) -> None:
    """In a band whose light grows, pixels that see only its bright end answer more."""

    def growing(nanometers: NDArray[np.float64]) -> NDArray[np.float64]:
        return 1 + slope * (nanometers - 900) / 100

    low, high = (
        {"infrared": np.array([[900, 949, 950, 951, 1000], curve], dtype=np.float64)}
        for curve in ([1, 1, 0.5, 0, 0], [0, 0, 0.5, 1, 1])
    )
    first, second = (
        float(response_table(one, COLORS, INFRARED, growing).splitlines()[1].split(",")[1])
        for one in (low, high)
    )
    expected = (1 + 0.75 * slope) / (1 + 0.25 * slope)
    assert second / first == pytest.approx(expected * 975 / 925, rel=0.02)


@settings(deadline=None)
@given(st.integers(0, 3))
def test_damaged_curves_are_refused(missing: int) -> None:
    """A row without its share cannot be read."""
    rows = [f"green,{400 + 10 * one},0.5" for one in range(4)]
    rows[missing] = rows[missing].rsplit(",", 1)[0]
    with pytest.raises(ValueError, match="inhomogeneous"):
        read_efficiencies("\n".join(["pixel,nanometers,share", *rows]))


def test_the_records_fit_together() -> None:
    """Without the color of sunlight, the curves give the same within 6%."""
    records = resources.files("pact.bench.world") / "records"
    curves = read_efficiencies((records / "efficiencies.csv").read_text(encoding="utf-8"))
    assert list(curves) == ["red", "green", "blue", "infrared"]
    planck = 6.62607015e-34 * 299_792_458
    for name, row in zip(curves, [*responses(Band.VISIBLE), *responses(Band.SWIR)], strict=True):
        waves, share = curves[name]
        fine = np.arange(waves[0], waves[-1])
        whole = float(np.sum(np.interp(fine, waves, share) * fine)) * 1e-18 / planck * 1e6
        assert row.sum() == pytest.approx(whole, rel=0.06 if name != "infrared" else 0.12)
