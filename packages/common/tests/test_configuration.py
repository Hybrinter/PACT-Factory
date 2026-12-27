"""Unit tests for pact.common.contracts.configuration, with the real config/flight.toml."""

import copy
import json
import math
import tomllib
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.common.contracts.configuration import Configuration, read_configuration

FLIGHT = Path(__file__).parents[3] / "config/flight.toml"
TABLES = tomllib.loads(FLIGHT.read_text(encoding="utf-8"))
TINY = 1e-9
RIGHT_ANGLE = 90


def changed(**values: object) -> dict[str, Any]:
    """Replace settings, written as `tracking__exit_angle_deg`."""
    tables = copy.deepcopy(TABLES)
    for name, value in values.items():
        *place, last = name.split("__")
        table = tables
        for part in place:
            table = table[part]
        assert last in table
        table[last] = value
    return tables


def bench(tables: dict[str, Any]) -> Configuration:
    return read_configuration(tables, allow_assumed=True)


def chosen(tables: dict[str, Any]) -> dict[str, Any]:
    """Turn every guess into a choice, as the owner will."""
    text = json.dumps(tables).replace('"assumed ', '"')
    return json.loads(text, object_hook=lambda t: {k: plain(k, v) for k, v in t.items()})


def plain(name: str, value: object) -> object:
    if name in {"name", "sha256"} or not isinstance(value, str):
        return value
    return float(value) if "." in value else int(value)


def test_the_real_file_works_on_the_bench_with_the_right_units() -> None:
    settings = bench(TABLES)
    assert float(settings.tracking.exit_angle) == pytest.approx(math.radians(5))
    assert float(settings.tracking.fastest_rewind) == pytest.approx(math.radians(2))
    assert settings.storage.stored_without_plumes == 0.5


def test_a_guess_cannot_fly_but_the_same_choice_can() -> None:
    with pytest.raises(ValueError, match="nobody has chosen"):
        read_configuration(TABLES, allow_assumed=False)
    assert read_configuration(chosen(TABLES), allow_assumed=False) == bench(TABLES)


@given(st.permutations(["name", "model", "imaging", "tracking", "pointing", "storage"]))
def test_the_order_of_a_file_does_not_matter(order: list[str]) -> None:
    shuffled = {name: TABLES[name] for name in order}
    assert bench(shuffled | TABLES) == bench(TABLES)
    del shuffled[order[0]]
    with pytest.raises(ValueError, match="is missing"):
        bench(shuffled)


@given(st.text(st.characters(categories=["L"]), min_size=1))
def test_a_misspelled_name_is_refused(name: str) -> None:
    with pytest.raises(ValueError, match="there is no setting"):
        bench(TABLES | {f"x{name}": 1})


NAMES = [
    ("name", "name"),
    ("model__name", "model.name"),
    ("calibration__name", "calibration.name"),
]
NUMBERS: dict[str, tuple[str, float]] = {
    "requirements__least_plumes_found": ("requirements.least_plumes_found", 0.25),
    "requirements__most_false_alarms": ("requirements.most_false_alarms", 0.25),
    "requirements__time_limit_s": ("requirements.time_limit", 0.25),
    "imaging__visible__duration_s": ("imaging.visible.duration", 0.25),
    "imaging__visible__gain": ("imaging.visible.gain", 0.25),
    "imaging__swir__duration_s": ("imaging.swir.duration", 0.25),
    "imaging__swir__gain": ("imaging.swir.gain", 0.25),
    "imaging__search_interval_s": ("imaging.search_interval", 7),
    "imaging__tracking_interval_s": ("imaging.tracking_interval", 7),
    "imaging__largest_duty": ("imaging.largest_duty", 0.25),
    "detection__score_threshold": ("detection.score_threshold", 0.25),
    "detection__smallest_plume_px": ("detection.smallest_plume", 7),
    "detection__tile_overlap_px": ("detection.tile_overlap", 7),
    "tracking__earliest_confirmation_s": ("tracking.earliest_confirmation", 0.25),
    "tracking__confirmation_time_s": ("tracking.confirmation_time", 7),
    "tracking__confirmation_distance_rad": ("tracking.confirmation_distance", 0.25),
    "tracking__longest_gap_s": ("tracking.longest_gap", 7),
    "tracking__encounter_separation_s": ("tracking.encounter_separation", 77),
    "tracking__request_interval_s": ("tracking.request_interval", 7),
    "tracking__largest_smear_px": ("tracking.largest_smear", 7),
    "tracking__speed_error": ("tracking.speed_error", 0.25),
    "tracking__oldest_orbit_data_s": ("tracking.oldest_orbit_data", 7),
    "estimation__position_noise_px": ("estimation.position_noise", 7),
    "estimation__noise_memory_s": ("estimation.noise_memory", 7),
    "estimation__first_drift_rad_per_s": ("estimation.first_drift", 7),
    "estimation__drift_change_rad_per_s": ("estimation.drift_change", 7),
    "estimation__first_surprise_rad": ("estimation.first_surprise", 0.001),
    "estimation__surprise_growth_rad_per_s": ("estimation.surprise_growth", 7),
    "estimation__largest_surprise_rad": ("estimation.largest_surprise", 7),
    "pointing__error_rad": ("pointing.error", 7),
    "pointing__error_duration_s": ("pointing.error_duration", 7),
    "pointing__correction_rad_per_s": ("pointing.correction", 7),
    "pointing__largest_correction_rad_per_s": ("pointing.largest_correction", 7),
    "pointing__largest_integral_rad_per_s": ("pointing.largest_integral", 0.001),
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
    assert found(bench(TABLES), place) != value
    assert found(bench(changed(**{name: value})), place) == value


def test_every_angle_arrives_where_it_belongs() -> None:
    settings = bench(
        changed(
            tracking__entry_angle_deg=40,
            tracking__exit_angle_deg=4,
            tracking__fastest_rewind_deg_per_s=3,
            tracking__slowest_rewind_deg_per_s=0.5,
        )
    ).tracking
    angles = (settings.entry_angle, settings.exit_angle)
    rates = (settings.fastest_rewind, settings.slowest_rewind)
    assert [math.degrees(a) for a in angles] == pytest.approx([40, 4])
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
        ("requirements__time_limit_s", (TINY,), (0, -1)),
        ("imaging__visible__duration_s", (TINY, 1), (0, -1, 1 + TINY)),
        ("imaging__swir__duration_s", (TINY, 1), (0, -1, 1 + TINY)),
        ("imaging__visible__gain", (TINY,), (0, -1)),
        ("imaging__swir__gain", (TINY,), (0, -1)),
        ("imaging__search_interval_s", (0.0017,), (0.0016,)),
        ("imaging__tracking_interval_s", (0.0017,), (0.0016,)),
        ("imaging__largest_duty", (TINY, 1), (0, 1 + TINY)),
        ("detection__score_threshold", (0, 1), (-TINY, 1 + TINY)),
        ("detection__smallest_plume_px", (1,), (0,)),
        ("detection__tile_overlap_px", (0,), (-1,)),
        ("tracking__entry_angle_deg", (5 + TINY, RIGHT_ANGLE), (5, RIGHT_ANGLE + TINY)),
        ("tracking__exit_angle_deg", (0, 45 - TINY), (-TINY, 45)),
        ("tracking__earliest_confirmation_s", (0, 5 - TINY), (-TINY, 5)),
        ("tracking__confirmation_time_s", (0.8 + TINY,), (0.8,)),
        ("tracking__confirmation_distance_rad", (TINY,), (0,)),
        ("tracking__longest_gap_s", (TINY, 60), (0, 60 + TINY)),
        ("tracking__encounter_separation_s", (15,), (15 - TINY,)),
        ("tracking__request_interval_s", (TINY,), (0,)),
        ("tracking__fastest_rewind_deg_per_s", (1,), (1 - TINY,)),
        ("tracking__slowest_rewind_deg_per_s", (TINY, 2), (0, 2 + TINY)),
        ("tracking__largest_smear_px", (TINY,), (0,)),
        ("tracking__speed_error", (0, 1 - TINY), (-TINY, 1)),
        ("tracking__oldest_orbit_data_s", (TINY,), (0,)),
        ("estimation__position_noise_px", (TINY,), (0,)),
        ("estimation__noise_memory_s", (TINY,), (0,)),
        ("estimation__first_drift_rad_per_s", (TINY,), (0,)),
        ("estimation__drift_change_rad_per_s", (TINY,), (0,)),
        ("estimation__first_surprise_rad", (TINY, 0.025), (0, 0.026)),
        ("estimation__surprise_growth_rad_per_s", (TINY,), (0,)),
        ("estimation__largest_surprise_rad", (0.008,), (0.007,)),
        ("pointing__error_rad", (TINY,), (0,)),
        ("pointing__error_duration_s", (TINY,), (0,)),
        ("pointing__correction_rad_per_s", (TINY,), (0,)),
        ("pointing__largest_integral_rad_per_s", (TINY, 0.03), (0, 0.031)),
        ("pointing__largest_correction_rad_per_s", (0.003,), (0.002,)),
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
        ("estimation__noise_memory_s", 0, "every amount is positive"),
        ("estimation__largest_surprise_rad", 0, "the largest surprise is at least the first"),
        ("pointing__error_rad", 0, "every amount is positive"),
        ("pointing__largest_correction_rad_per_s", 0, "the integral is part of the correction"),
        ("storage__reserved_bytes", 10**13, "the reserve is smaller than the drive"),
    ],
)
def test_the_operator_reads_which_rule_was_broken(name: str, value: object, said: str) -> None:
    with pytest.raises(ValueError, match=f"^{said}$"):
        bench(changed(**{name: value}))
