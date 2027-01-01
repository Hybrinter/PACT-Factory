"""Tests of how fast a rewind may turn. All numbers for motor and exposures are assumed."""

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.common.contracts.configuration import Exposure, TrackingSettings
from pact.common.contracts.units import Pixels, Radians, RadiansPerSecond, Seconds
from pact.common.imaging.align import Alignment
from pact.flight.tracking.geometry import View
from pact.flight.tracking.rewind import (
    PlannedFrame,
    expected_smear,
    plan_frames,
    rewind_rate,
    rewind_request,
)

VIEW = View(height=1080, width=2048, focal_length=Pixels(0.1 / 6.9e-6))
ALIGNMENT = Alignment(
    rotation=Radians(0.0), scale=0.69, row_shift=Pixels(0.0), column_shift=Pixels(0.0)
)
SLOWEST = RadiansPerSecond(math.radians(1))
FASTEST = RadiansPerSecond(math.radians(2))
SETTINGS = TrackingSettings(
    entry_angle=Radians(math.radians(45)),
    exit_angle=Radians(math.radians(85)),
    min_confirmation_delay=Seconds(0.8),
    max_confirmation_delay=Seconds(5.0),
    max_confirmation_angle=Radians(0.012),
    max_plume_gap_duration=Seconds(15.0),
    min_encounter_separation_duration=Seconds(60.0),
    pointing_request_interval=Seconds(0.2),
    max_rewind_rate=FASTEST,
    min_rewind_rate=SLOWEST,
    max_rewind_smear=Pixels(1.0),
    max_motor_overspeed_share=0.1,
    max_orbit_data_age=Seconds(1e6),
)
NEAR_EXIT = RadiansPerSecond(0.0163)
NEAR_ENTRY = RadiansPerSecond(0.0074)
EXPOSURES = st.floats(1e-5, 0.1)


def frames(visible: float, swir: float) -> tuple[PlannedFrame, PlannedFrame]:
    return plan_frames(
        Exposure(exposure_duration=Seconds(visible), gain_factor=1.0),
        Exposure(exposure_duration=Seconds(swir), gain_factor=2.0),
        VIEW,
        ALIGNMENT,
    )


def test_each_frame_has_the_exposure_and_the_pixels_of_its_own_camera() -> None:
    visible, swir = frames(0.001, 0.002)
    assert (visible.exposure, swir.exposure) == (0.001, 0.002)
    assert float(visible.focal_length) == pytest.approx(0.1 / 6.9e-6)
    assert float(swir.focal_length) == pytest.approx(0.05 / 5e-6)


def test_smear_near_nadir_agrees_with_a_calculation_by_hand() -> None:
    visible, swir = frames(0.001, 0.001)
    assert float(expected_smear(-FASTEST, NEAR_EXIT, visible)) == pytest.approx(0.742, abs=0.001)
    assert float(expected_smear(-FASTEST, NEAR_EXIT, swir)) == pytest.approx(0.512, abs=0.001)


@given(ground=st.floats(-0.02, 0.02), faster=st.floats(-0.1, 0.1), exposure=EXPOSURES)
def test_only_turning_differently_from_the_ground_smears(
    ground: float, faster: float, exposure: float
) -> None:
    frame = frames(exposure, exposure)[0]
    ground_rate = RadiansPerSecond(ground)
    smear = expected_smear(ground_rate + RadiansPerSecond(faster), ground_rate, frame)
    assert expected_smear(ground_rate, ground_rate, frame) == 0
    assert float(smear) == pytest.approx(abs(faster) * exposure * 0.1 / 6.9e-6, abs=1e-9)


def test_smear_does_not_depend_on_the_direction() -> None:
    frame = frames(0.001, 0.001)[0]
    there = expected_smear(RadiansPerSecond(0.01), RadiansPerSecond(-0.02), frame)
    back = expected_smear(RadiansPerSecond(-0.01), RadiansPerSecond(0.02), frame)
    assert there == back
    assert float(there) == pytest.approx(0.435, abs=0.001)


def test_short_exposures_allow_full_speed() -> None:
    assert rewind_rate(NEAR_EXIT, frames(0.001, 0.001), SETTINGS) == -FASTEST


@pytest.mark.parametrize(("visible", "swir"), [(0.0016, 0.0001), (0.0001, 0.0016 / 0.69)])
def test_the_camera_that_smears_more_slows_the_rewind(visible: float, swir: float) -> None:
    rate = rewind_rate(NEAR_EXIT, frames(visible, swir), SETTINGS)
    assert float(rate) == pytest.approx(-(6.9e-5 / 0.0016 - 0.0163) / 1.1)


def test_a_rewind_gets_faster_as_the_ground_passes_more_slowly() -> None:
    planned = frames(0.0016, 0.0016)
    near, far = (rewind_rate(rate, planned, SETTINGS) for rate in (NEAR_EXIT, NEAR_ENTRY))
    assert -SLOWEST > near > far > -FASTEST


@pytest.mark.parametrize("exposure", [0.0025, 0.0045, 1.0])
def test_a_rewind_goes_on_even_if_the_ground_smears_the_images(exposure: float) -> None:
    assert rewind_rate(NEAR_EXIT, frames(exposure, 0.001), SETTINGS) == -SLOWEST


@given(visible=EXPOSURES, swir=EXPOSURES, ground=st.floats(0.0, 0.02), error=st.floats(-0.1, 0.1))
def test_no_frame_smears_too_much_unless_the_rewind_is_slowest(
    visible: float, swir: float, ground: float, error: float
) -> None:
    planned = frames(visible, swir)
    ground_rate = RadiansPerSecond(ground)
    rate = rewind_rate(ground_rate, planned, SETTINGS)
    assert -FASTEST <= rate <= -SLOWEST
    if rate < -SLOWEST:
        smears = [expected_smear(rate * (1 + error), ground_rate, frame) for frame in planned]
        assert float(max(smears)) <= float(SETTINGS.max_rewind_smear) + 1e-9


@given(visible=EXPOSURES, swir=EXPOSURES, ground=st.floats(0.0, 0.02))
def test_a_rewind_is_no_slower_than_it_has_to_be(
    visible: float, swir: float, ground: float
) -> None:
    planned = frames(visible, swir)
    ground_rate = RadiansPerSecond(ground)
    rate = rewind_rate(ground_rate, planned, SETTINGS)
    if rate > -FASTEST:
        fast_motor = rate * (1 + SETTINGS.max_motor_overspeed_share)
        smears = [expected_smear(fast_motor, ground_rate, frame) for frame in planned]
        assert float(max(smears)) >= float(SETTINGS.max_rewind_smear) - 1e-9


@pytest.mark.parametrize("exposure", [0.0, -0.001, math.nan])
def test_an_exposure_has_to_be_positive(exposure: float) -> None:
    planned = PlannedFrame(exposure=Seconds(exposure), focal_length=Pixels(1e4))
    with pytest.raises(ValueError, match="smear"):
        rewind_rate(NEAR_EXIT, (frames(0.001, 0.001)[0], planned), SETTINGS)


def test_a_focal_length_has_to_be_positive() -> None:
    planned = PlannedFrame(exposure=Seconds(0.001), focal_length=Pixels(0.0))
    with pytest.raises(ValueError, match="smear"):
        rewind_rate(NEAR_EXIT, (planned,), SETTINGS)


def test_there_has_to_be_a_frame() -> None:
    with pytest.raises(ValueError, match="smear"):
        rewind_rate(NEAR_EXIT, (), SETTINGS)


@given(
    angle=st.floats(0.0, 1.5),
    measured_at=st.floats(0.0, 1e8),
    rate=st.floats(-0.04, -0.01),
    lifetime=st.floats(0.1, 10.0),
)
def test_a_request_starts_where_the_gimbal_was_measured(
    angle: float, measured_at: float, rate: float, lifetime: float
) -> None:
    request = rewind_request(
        Radians(angle), Seconds(measured_at), RadiansPerSecond(rate), Seconds(lifetime)
    )
    assert (request.gimbal_angle, request.valid_at_uptime) == (angle, measured_at)
    assert request.rate == rate
    assert float(request.expires_at_uptime) == measured_at + lifetime
