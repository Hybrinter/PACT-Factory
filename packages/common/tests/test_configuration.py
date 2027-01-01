"""Unit tests for pact.common.contracts.configuration.

They use values of their own, so that tuning config/books/flight_settings.json breaks none of them.
Only the first two tests read the real book, and they hold whatever its values and statuses are.
"""

import json
import math
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.common.contracts.configuration import FlightSettings, read_flight_settings
from pact.common.settings_file import CardPurpose, CardValues, make_card, read_card

BOOK = (Path(__file__).parents[3] / "config/books/flight_settings.json").read_bytes()
TINY = 1e-9
RIGHT_ANGLE = math.pi / 2
EXIT, ENTRY = math.radians(85), math.radians(45)
SLOWEST, FASTEST = math.radians(1), math.radians(2)
VALUES: dict[str, object] = {
    "calibration.name": "no-calibration",
    "calibration.sha256": "0" * 64,
    "detection.plume_score_threshold": 0.5,
    "detection.min_plume_pixels": 20,
    "detection.tile_overlap_pixels": 32,
    "estimation.drift_rate_change_uncertainty": 0.0001,
    "estimation.initial_drift_rate_uncertainty": 0.001,
    "estimation.initial_residual_tolerance": 0.008,
    "estimation.max_residual_tolerance": 0.025,
    "estimation.noise_correlation_duration": 2,
    "estimation.plume_position_noise": 100,
    "estimation.residual_tolerance_growth_rate": 0.002,
    "imaging.max_camera_duty_share": 0.4,
    "imaging.search_capture_interval": 1,
    "imaging.swir.exposure_duration": 0.0017,
    "imaging.swir.gain_factor": 1,
    "imaging.tracking_capture_interval": 1,
    "imaging.visible.exposure_duration": 0.0012,
    "imaging.visible.gain_factor": 1,
    "model.name": "no-model",
    "model.sha256": "0" * 64,
    "settings_name": "draft",
    "pointing.lqr_rate_correction": 0.0022,
    "pointing.lqr_angle_error": 0.0035,
    "pointing.lqr_error_duration": 13,
    "pointing.max_rate_correction": 0.03,
    "pointing.max_integral_rate_correction": 0.003,
    "model_requirements.min_plumes_found_share": 0.9,
    "model_requirements.max_false_alarm_share": 0.1,
    "model_requirements.max_inference_duration": 1,
    "storage.downlinked_no_plume_share": 0.5,
    "storage.downlink_quality_weight": 1,
    "storage.reserved_drive_bytes": 4 * 10**11,
    "storage.stored_no_plume_share": 0.5,
    "tracking.max_confirmation_angle": 0.012,
    "tracking.max_confirmation_delay": 5,
    "tracking.min_confirmation_delay": 0.8,
    "tracking.min_encounter_separation_duration": 60,
    "tracking.entry_angle": ENTRY,
    "tracking.exit_angle": EXIT,
    "tracking.max_rewind_rate": FASTEST,
    "tracking.max_rewind_smear": 1,
    "tracking.max_plume_gap_duration": 15,
    "tracking.max_orbit_data_age": 604800,
    "tracking.pointing_request_interval": 0.2,
    "tracking.min_rewind_rate": SLOWEST,
    "tracking.max_motor_overspeed_share": 0.1,
}


def changed(**values: object) -> dict[str, object]:
    """Replace settings, written as `tracking__exit_angle`."""
    new = {name.replace("__", "."): value for name, value in values.items()}
    assert new.keys() <= VALUES.keys()
    return VALUES | new


def bench(values: dict[str, object]) -> FlightSettings:
    file = CardValues(values)
    settings = read_flight_settings(file)
    file.finish()
    return settings


def settle(entry: dict[str, object]) -> dict[str, object]:
    """Accept one value of a book for flight, and take the stand-in where there is no value."""
    if "status" not in entry:
        return entry
    value = entry["bench_value"] if entry["value"] is None else entry["value"]
    return {**entry, "value": value, "status": "settled"}


def test_the_real_book_works_on_the_bench() -> None:
    card = make_card(BOOK, read_flight_settings, CardPurpose.TEST)
    assert json.loads(card)["settings"].keys() == VALUES.keys()
    read_card(card, read_flight_settings, allow_test=True)
    with pytest.raises(ValueError, match="not a flight card"):
        read_card(card, read_flight_settings, allow_test=False)


def test_the_real_book_can_fly_once_everything_is_settled() -> None:
    book = json.dumps(json.loads(BOOK, object_hook=settle)).encode()
    card = make_card(book, read_flight_settings, CardPurpose.FLIGHT)
    read_card(card, read_flight_settings, allow_test=False)


@given(st.sampled_from(sorted(VALUES)))
def test_no_setting_may_be_missing(name: str) -> None:
    with pytest.raises(ValueError, match=f"`{name}` is missing"):
        bench({key: value for key, value in VALUES.items() if key != name})


@given(st.text(st.characters(categories=["L"]), min_size=1))
def test_a_misspelled_name_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="there is no setting"):
        bench(VALUES | {f"x{name}": 1})


NAMES = [
    ("settings_name", "settings_name"),
    ("model__name", "model.name"),
    ("calibration__name", "calibration.name"),
]
NUMBERS: dict[str, tuple[str, float]] = {
    "model_requirements__min_plumes_found_share": (
        "model_requirements.min_plumes_found_share",
        0.25,
    ),
    "model_requirements__max_false_alarm_share": ("model_requirements.max_false_alarm_share", 0.25),
    "model_requirements__max_inference_duration": (
        "model_requirements.max_inference_duration",
        0.25,
    ),
    "imaging__visible__exposure_duration": ("imaging.visible.exposure_duration", 0.25),
    "imaging__visible__gain_factor": ("imaging.visible.gain_factor", 0.25),
    "imaging__swir__exposure_duration": ("imaging.swir.exposure_duration", 0.25),
    "imaging__swir__gain_factor": ("imaging.swir.gain_factor", 0.25),
    "imaging__search_capture_interval": ("imaging.search_capture_interval", 7),
    "imaging__tracking_capture_interval": ("imaging.tracking_capture_interval", 7),
    "imaging__max_camera_duty_share": ("imaging.max_camera_duty_share", 0.25),
    "detection__plume_score_threshold": ("detection.plume_score_threshold", 0.25),
    "detection__min_plume_pixels": ("detection.min_plume_pixels", 7),
    "detection__tile_overlap_pixels": ("detection.tile_overlap_pixels", 7),
    "tracking__min_confirmation_delay": ("tracking.min_confirmation_delay", 0.25),
    "tracking__max_confirmation_delay": ("tracking.max_confirmation_delay", 7),
    "tracking__max_confirmation_angle": ("tracking.max_confirmation_angle", 0.25),
    "tracking__max_plume_gap_duration": ("tracking.max_plume_gap_duration", 7),
    "tracking__min_encounter_separation_duration": (
        "tracking.min_encounter_separation_duration",
        77,
    ),
    "tracking__pointing_request_interval": ("tracking.pointing_request_interval", 7),
    "tracking__max_rewind_smear": ("tracking.max_rewind_smear", 7),
    "tracking__max_motor_overspeed_share": ("tracking.max_motor_overspeed_share", 0.25),
    "tracking__max_orbit_data_age": ("tracking.max_orbit_data_age", 7),
    "estimation__plume_position_noise": ("estimation.plume_position_noise", 7),
    "estimation__noise_correlation_duration": ("estimation.noise_correlation_duration", 7),
    "estimation__initial_drift_rate_uncertainty": ("estimation.initial_drift_rate_uncertainty", 7),
    "estimation__drift_rate_change_uncertainty": ("estimation.drift_rate_change_uncertainty", 7),
    "estimation__initial_residual_tolerance": ("estimation.initial_residual_tolerance", 0.001),
    "estimation__residual_tolerance_growth_rate": ("estimation.residual_tolerance_growth_rate", 7),
    "estimation__max_residual_tolerance": ("estimation.max_residual_tolerance", 7),
    "pointing__lqr_angle_error": ("pointing.lqr_angle_error", 7),
    "pointing__lqr_error_duration": ("pointing.lqr_error_duration", 7),
    "pointing__lqr_rate_correction": ("pointing.lqr_rate_correction", 7),
    "pointing__max_rate_correction": ("pointing.max_rate_correction", 7),
    "pointing__max_integral_rate_correction": ("pointing.max_integral_rate_correction", 0.001),
    "storage__reserved_drive_bytes": ("storage.reserved_drive_bytes", 7),
    "storage__stored_no_plume_share": ("storage.stored_no_plume_share", 0.25),
    "storage__downlinked_no_plume_share": ("storage.downlinked_no_plume_share", 0.25),
    "storage__downlink_quality_weight": ("storage.downlink_quality_weight", 7),
}


def found(settings: object, place: str) -> object:
    for part in place.split("."):
        settings = getattr(settings, part)
    return settings


@pytest.mark.parametrize(("name", "place"), NAMES)
def test_every_name_arrives_where_it_belongs(name: str, place: str) -> None:
    assert found(bench(changed(**{name: "other"})), place) == "other"
    with pytest.raises(ValueError, match="needs a name"):
        bench(changed(**{name: ""}))


@pytest.mark.parametrize("name", NUMBERS)
def test_every_number_arrives_where_it_belongs(name: str) -> None:
    place, value = NUMBERS[name]
    assert found(bench(VALUES), place) != value
    assert found(bench(changed(**{name: value})), place) == value


def test_every_angle_arrives_where_it_belongs() -> None:
    settings = bench(
        changed(
            tracking__entry_angle=math.radians(40),
            tracking__exit_angle=math.radians(84),
            tracking__max_rewind_rate=math.radians(3),
            tracking__min_rewind_rate=math.radians(0.5),
        )
    ).tracking
    angles = (settings.entry_angle, settings.exit_angle)
    rates = (settings.max_rewind_rate, settings.min_rewind_rate)
    assert [math.degrees(a) for a in angles] == pytest.approx([40, 84])
    assert [math.degrees(rate) for rate in rates] == pytest.approx([3, 0.5])


@pytest.mark.parametrize("digest", ["", "0" * 63, "0" * 65, "G" * 64, "A" * 64, "0" * 64 + "\n"])
def test_a_digest_has_64_digits(digest: str) -> None:
    assert bench(changed(model__sha256="0f" * 32)).model.sha256 == "0f" * 32
    with pytest.raises(ValueError, match="digest"):
        bench(changed(model__sha256=digest))


@pytest.mark.parametrize(
    ("name", "allowed", "refused"),
    [
        ("model_requirements__min_plumes_found_share", (0, 1), (-TINY, 1 + TINY)),
        ("model_requirements__max_false_alarm_share", (0, 1), (-TINY, 1 + TINY)),
        ("model_requirements__max_inference_duration", (TINY,), (0, -1)),
        ("imaging__visible__exposure_duration", (TINY, 1), (0, -1, 1 + TINY)),
        ("imaging__swir__exposure_duration", (TINY, 1), (0, -1, 1 + TINY)),
        ("imaging__visible__gain_factor", (TINY,), (0, -1)),
        ("imaging__swir__gain_factor", (TINY,), (0, -1)),
        ("imaging__search_capture_interval", (0.0017,), (0.0016,)),
        ("imaging__tracking_capture_interval", (0.0017,), (0.0016,)),
        ("imaging__max_camera_duty_share", (TINY, 1), (0, 1 + TINY)),
        ("detection__plume_score_threshold", (0, 1), (-TINY, 1 + TINY)),
        ("detection__min_plume_pixels", (1,), (0,)),
        ("detection__tile_overlap_pixels", (0,), (-1,)),
        (
            "tracking__entry_angle",
            (RIGHT_ANGLE - EXIT + TINY, RIGHT_ANGLE),
            (0, RIGHT_ANGLE + TINY),
        ),
        (
            "tracking__exit_angle",
            (RIGHT_ANGLE - ENTRY + TINY, RIGHT_ANGLE),
            (0, RIGHT_ANGLE + TINY),
        ),
        ("tracking__min_confirmation_delay", (0, 5 - TINY), (-TINY, 5)),
        ("tracking__max_confirmation_delay", (0.8 + TINY,), (0.8,)),
        ("tracking__max_confirmation_angle", (TINY,), (0,)),
        ("tracking__max_plume_gap_duration", (TINY, 60), (0, 60 + TINY)),
        ("tracking__min_encounter_separation_duration", (15,), (15 - TINY,)),
        ("tracking__pointing_request_interval", (TINY,), (0,)),
        ("tracking__max_rewind_rate", (SLOWEST,), (SLOWEST - TINY,)),
        ("tracking__min_rewind_rate", (TINY, FASTEST), (0, FASTEST + TINY)),
        ("tracking__max_rewind_smear", (TINY,), (0,)),
        ("tracking__max_motor_overspeed_share", (0, 1 - TINY), (-TINY, 1)),
        ("tracking__max_orbit_data_age", (TINY,), (0,)),
        ("estimation__plume_position_noise", (TINY,), (0,)),
        ("estimation__noise_correlation_duration", (TINY,), (0,)),
        ("estimation__initial_drift_rate_uncertainty", (TINY,), (0,)),
        ("estimation__drift_rate_change_uncertainty", (TINY,), (0,)),
        ("estimation__initial_residual_tolerance", (TINY, 0.025), (0, 0.026)),
        ("estimation__residual_tolerance_growth_rate", (TINY,), (0,)),
        ("estimation__max_residual_tolerance", (0.008,), (0.007,)),
        ("pointing__lqr_angle_error", (TINY,), (0,)),
        ("pointing__lqr_error_duration", (TINY,), (0,)),
        ("pointing__lqr_rate_correction", (TINY,), (0,)),
        ("pointing__max_integral_rate_correction", (TINY, 0.03), (0, 0.031)),
        ("pointing__max_rate_correction", (0.003,), (0.002,)),
        ("storage__reserved_drive_bytes", (0, 4 * 10**12 - 1), (-1, 4 * 10**12)),
        ("storage__stored_no_plume_share", (0, 1), (-TINY, 1 + TINY)),
        ("storage__downlinked_no_plume_share", (0, 1), (-TINY, 1 + TINY)),
        ("storage__downlink_quality_weight", (0,), (-TINY,)),
    ],
)
def test_every_range_ends_where_it_should(
    name: str, allowed: tuple[float, ...], refused: tuple[float, ...]
) -> None:
    for value in allowed:
        bench(changed(**{name: value}))
    for value in refused:
        with pytest.raises(ValueError, match=r"^[a-z]"):
            bench(changed(**{name: value}))


@pytest.mark.parametrize(
    ("name", "value", "said"),
    [
        ("model__name", "", "an uploaded file needs a name"),
        ("calibration__sha256", "0", "a digest has 64 digits from 0 to f"),
        ("estimation__noise_correlation_duration", 0, "every amount is positive"),
        (
            "estimation__max_residual_tolerance",
            0,
            "the largest residual tolerance is at least the first",
        ),
        ("pointing__lqr_angle_error", 0, "every amount is positive"),
        ("pointing__max_rate_correction", 0, "the integral is part of the correction"),
        ("storage__reserved_drive_bytes", 10**13, "the reserve is smaller than the drive"),
    ],
)
def test_the_operator_reads_which_rule_was_broken(name: str, value: object, said: str) -> None:
    with pytest.raises(ValueError, match=f"^{said}$"):
        bench(changed(**{name: value}))
