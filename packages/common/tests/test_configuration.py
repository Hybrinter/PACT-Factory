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

from pact.common.contracts.configuration import Configuration, read_configuration
from pact.common.settings_file import Purpose, SettingsFile, make_card, read_card

BOOK = (Path(__file__).parents[3] / "config/books/flight_settings.json").read_bytes()
TINY = 1e-9
RIGHT_ANGLE = math.pi / 2
EXIT, ENTRY = math.radians(85), math.radians(45)
SLOWEST, FASTEST = math.radians(1), math.radians(2)
VALUES: dict[str, object] = {
    "calibration.name": "no-calibration",
    "calibration.sha256": "0" * 64,
    "detection.score_threshold": 0.5,
    "detection.smallest_plume": 20,
    "detection.tile_overlap": 32,
    "estimation.drift_change": 0.0001,
    "estimation.first_drift": 0.001,
    "estimation.first_surprise": 0.008,
    "estimation.largest_surprise": 0.025,
    "estimation.noise_memory": 2,
    "estimation.position_noise": 100,
    "estimation.surprise_growth": 0.002,
    "imaging.largest_duty": 0.4,
    "imaging.search_interval": 1,
    "imaging.swir.duration": 0.0017,
    "imaging.swir.gain": 1,
    "imaging.tracking_interval": 1,
    "imaging.visible.duration": 0.0012,
    "imaging.visible.gain": 1,
    "model.name": "no-model",
    "model.sha256": "0" * 64,
    "name": "draft",
    "pointing.correction": 0.0022,
    "pointing.error": 0.0035,
    "pointing.error_duration": 13,
    "pointing.largest_correction": 0.03,
    "pointing.largest_integral": 0.003,
    "requirements.least_plumes_found": 0.9,
    "requirements.most_false_alarms": 0.1,
    "requirements.time_limit": 1,
    "storage.downlinked_without_plumes": 0.5,
    "storage.drive_bytes": 4 * 10**12,
    "storage.quality_preference": 1,
    "storage.reserved_bytes": 4 * 10**11,
    "storage.stored_without_plumes": 0.5,
    "tracking.confirmation_distance": 0.012,
    "tracking.confirmation_time": 5,
    "tracking.earliest_confirmation": 0.8,
    "tracking.encounter_separation": 60,
    "tracking.entry_angle": ENTRY,
    "tracking.exit_angle": EXIT,
    "tracking.fastest_rewind": FASTEST,
    "tracking.largest_smear": 1,
    "tracking.longest_gap": 15,
    "tracking.oldest_orbit_data": 604800,
    "tracking.request_interval": 0.2,
    "tracking.slowest_rewind": SLOWEST,
    "tracking.speed_error": 0.1,
}


def changed(**values: object) -> dict[str, object]:
    """Replace settings, written as `tracking__exit_angle`."""
    new = {name.replace("__", "."): value for name, value in values.items()}
    assert new.keys() <= VALUES.keys()
    return VALUES | new


def bench(values: dict[str, object]) -> Configuration:
    file = SettingsFile(values)
    settings = read_configuration(file)
    file.finish()
    return settings


def settle(entry: dict[str, object]) -> dict[str, object]:
    """Accept one value of a book for flight, and take the stand-in where there is no value."""
    if "status" not in entry:
        return entry
    value = entry["bench"] if entry["value"] is None else entry["value"]
    return {**entry, "value": value, "status": "settled"}


def test_the_real_book_works_on_the_bench() -> None:
    card = make_card(BOOK, read_configuration, Purpose.TEST)
    assert json.loads(card)["settings"].keys() == VALUES.keys()
    read_card(card, read_configuration, allow_test=True)
    with pytest.raises(ValueError, match="not a flight card"):
        read_card(card, read_configuration, allow_test=False)


def test_the_real_book_can_fly_once_everything_is_settled() -> None:
    book = json.dumps(json.loads(BOOK, object_hook=settle)).encode()
    card = make_card(book, read_configuration, Purpose.FLIGHT)
    read_card(card, read_configuration, allow_test=False)


@given(st.sampled_from(sorted(VALUES)))
def test_no_setting_may_be_missing(name: str) -> None:
    with pytest.raises(ValueError, match=f"`{name}` is missing"):
        bench({key: value for key, value in VALUES.items() if key != name})


@given(st.text(st.characters(categories=["L"]), min_size=1))
def test_a_misspelled_name_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="there is no setting"):
        bench(VALUES | {f"x{name}": 1})


NAMES = [
    ("name", "name"),
    ("model__name", "model.name"),
    ("calibration__name", "calibration.name"),
]
NUMBERS: dict[str, tuple[str, float]] = {
    "requirements__least_plumes_found": ("requirements.least_plumes_found", 0.25),
    "requirements__most_false_alarms": ("requirements.most_false_alarms", 0.25),
    "requirements__time_limit": ("requirements.time_limit", 0.25),
    "imaging__visible__duration": ("imaging.visible.duration", 0.25),
    "imaging__visible__gain": ("imaging.visible.gain", 0.25),
    "imaging__swir__duration": ("imaging.swir.duration", 0.25),
    "imaging__swir__gain": ("imaging.swir.gain", 0.25),
    "imaging__search_interval": ("imaging.search_interval", 7),
    "imaging__tracking_interval": ("imaging.tracking_interval", 7),
    "imaging__largest_duty": ("imaging.largest_duty", 0.25),
    "detection__score_threshold": ("detection.score_threshold", 0.25),
    "detection__smallest_plume": ("detection.smallest_plume", 7),
    "detection__tile_overlap": ("detection.tile_overlap", 7),
    "tracking__earliest_confirmation": ("tracking.earliest_confirmation", 0.25),
    "tracking__confirmation_time": ("tracking.confirmation_time", 7),
    "tracking__confirmation_distance": ("tracking.confirmation_distance", 0.25),
    "tracking__longest_gap": ("tracking.longest_gap", 7),
    "tracking__encounter_separation": ("tracking.encounter_separation", 77),
    "tracking__request_interval": ("tracking.request_interval", 7),
    "tracking__largest_smear": ("tracking.largest_smear", 7),
    "tracking__speed_error": ("tracking.speed_error", 0.25),
    "tracking__oldest_orbit_data": ("tracking.oldest_orbit_data", 7),
    "estimation__position_noise": ("estimation.position_noise", 7),
    "estimation__noise_memory": ("estimation.noise_memory", 7),
    "estimation__first_drift": ("estimation.first_drift", 7),
    "estimation__drift_change": ("estimation.drift_change", 7),
    "estimation__first_surprise": ("estimation.first_surprise", 0.001),
    "estimation__surprise_growth": ("estimation.surprise_growth", 7),
    "estimation__largest_surprise": ("estimation.largest_surprise", 7),
    "pointing__error": ("pointing.error", 7),
    "pointing__error_duration": ("pointing.error_duration", 7),
    "pointing__correction": ("pointing.correction", 7),
    "pointing__largest_correction": ("pointing.largest_correction", 7),
    "pointing__largest_integral": ("pointing.largest_integral", 0.001),
    "storage__drive_bytes": ("storage.drive_bytes", 5 * 10**12),
    "storage__reserved_bytes": ("storage.reserved_bytes", 7),
    "storage__stored_without_plumes": ("storage.stored_without_plumes", 0.25),
    "storage__downlinked_without_plumes": ("storage.downlinked_without_plumes", 0.25),
    "storage__quality_preference": ("storage.quality_preference", 7),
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
            tracking__fastest_rewind=math.radians(3),
            tracking__slowest_rewind=math.radians(0.5),
        )
    ).tracking
    angles = (settings.entry_angle, settings.exit_angle)
    rates = (settings.fastest_rewind, settings.slowest_rewind)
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
        ("requirements__least_plumes_found", (0, 1), (-TINY, 1 + TINY)),
        ("requirements__most_false_alarms", (0, 1), (-TINY, 1 + TINY)),
        ("requirements__time_limit", (TINY,), (0, -1)),
        ("imaging__visible__duration", (TINY, 1), (0, -1, 1 + TINY)),
        ("imaging__swir__duration", (TINY, 1), (0, -1, 1 + TINY)),
        ("imaging__visible__gain", (TINY,), (0, -1)),
        ("imaging__swir__gain", (TINY,), (0, -1)),
        ("imaging__search_interval", (0.0017,), (0.0016,)),
        ("imaging__tracking_interval", (0.0017,), (0.0016,)),
        ("imaging__largest_duty", (TINY, 1), (0, 1 + TINY)),
        ("detection__score_threshold", (0, 1), (-TINY, 1 + TINY)),
        ("detection__smallest_plume", (1,), (0,)),
        ("detection__tile_overlap", (0,), (-1,)),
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
        ("tracking__earliest_confirmation", (0, 5 - TINY), (-TINY, 5)),
        ("tracking__confirmation_time", (0.8 + TINY,), (0.8,)),
        ("tracking__confirmation_distance", (TINY,), (0,)),
        ("tracking__longest_gap", (TINY, 60), (0, 60 + TINY)),
        ("tracking__encounter_separation", (15,), (15 - TINY,)),
        ("tracking__request_interval", (TINY,), (0,)),
        ("tracking__fastest_rewind", (SLOWEST,), (SLOWEST - TINY,)),
        ("tracking__slowest_rewind", (TINY, FASTEST), (0, FASTEST + TINY)),
        ("tracking__largest_smear", (TINY,), (0,)),
        ("tracking__speed_error", (0, 1 - TINY), (-TINY, 1)),
        ("tracking__oldest_orbit_data", (TINY,), (0,)),
        ("estimation__position_noise", (TINY,), (0,)),
        ("estimation__noise_memory", (TINY,), (0,)),
        ("estimation__first_drift", (TINY,), (0,)),
        ("estimation__drift_change", (TINY,), (0,)),
        ("estimation__first_surprise", (TINY, 0.025), (0, 0.026)),
        ("estimation__surprise_growth", (TINY,), (0,)),
        ("estimation__largest_surprise", (0.008,), (0.007,)),
        ("pointing__error", (TINY,), (0,)),
        ("pointing__error_duration", (TINY,), (0,)),
        ("pointing__correction", (TINY,), (0,)),
        ("pointing__largest_integral", (TINY, 0.03), (0, 0.031)),
        ("pointing__largest_correction", (0.003,), (0.002,)),
        ("storage__reserved_bytes", (0, 4 * 10**12 - 1), (-1, 4 * 10**12)),
        ("storage__stored_without_plumes", (0, 1), (-TINY, 1 + TINY)),
        ("storage__downlinked_without_plumes", (0, 1), (-TINY, 1 + TINY)),
        ("storage__quality_preference", (0,), (-TINY,)),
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
        ("estimation__noise_memory", 0, "every amount is positive"),
        ("estimation__largest_surprise", 0, "the largest surprise is at least the first"),
        ("pointing__error", 0, "every amount is positive"),
        ("pointing__largest_correction", 0, "the integral is part of the correction"),
        ("storage__reserved_bytes", 10**13, "the reserve is smaller than the drive"),
    ],
)
def test_the_operator_reads_which_rule_was_broken(name: str, value: object, said: str) -> None:
    with pytest.raises(ValueError, match=f"^{said}$"):
        bench(changed(**{name: value}))
