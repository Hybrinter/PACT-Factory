"""Unit tests for pact.ground.settings, with the real config/ground.toml."""

import tomllib
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.common.contracts.units import Seconds
from pact.ground.settings import GroundSettings, read_ground_settings

FILE = Path(__file__).parents[3] / "config/ground.toml"


def tables(weekday: int, reserved: int, patience: float, share: float) -> dict[str, object]:
    return {
        "uplink": {"weekday_bytes": weekday, "reserved_bytes": reserved},
        "commands": {"patience_s": patience},
        "success": {"share_in_view": share},
    }


def test_the_real_file_works_on_the_bench() -> None:
    real = tomllib.loads(FILE.read_text(encoding="utf-8"))
    settings = read_ground_settings(real, allow_assumed=True)
    assert settings.weekday_bytes == 5_000_000
    assert settings.share_in_view == 0.95
    with pytest.raises(ValueError, match="nobody has chosen"):
        read_ground_settings(real, allow_assumed=False)


@given(
    free=st.integers(1, 10**9),
    reserved=st.integers(0, 10**9),
    patience=st.floats(1e-9, 1e9),
    share=st.floats(1e-9, 1),
)
def test_every_value_arrives_where_it_belongs(
    free: int, reserved: int, patience: float, share: float
) -> None:
    given_tables = tables(reserved + free, reserved, patience, share)
    assert read_ground_settings(given_tables, allow_assumed=False) == GroundSettings(
        weekday_bytes=reserved + free,
        reserved_bytes=reserved,
        patience=Seconds(patience),
        share_in_view=share,
    )


@pytest.mark.parametrize(
    ("wrong", "said"),
    [
        (tables(5, 5, 1, 1), "the reserve leaves nothing for files"),
        (tables(5, -1, 1, 1), "the reserve leaves nothing for files"),
        (tables(5, 1, 0, 1), "an answer takes some time"),
        (tables(5, 1, 1, 0), "the share in view lies above 0 and up to 1"),
        (tables(5, 1, 1, 1.01), "the share in view lies above 0 and up to 1"),
        (tables(5, 1, 1, 1) | {"x": 1}, "there is no setting x"),
    ],
)
def test_nonsense_is_refused(wrong: dict[str, object], said: str) -> None:
    with pytest.raises(ValueError, match=f"^{said}$"):
        read_ground_settings(wrong, allow_assumed=False)
