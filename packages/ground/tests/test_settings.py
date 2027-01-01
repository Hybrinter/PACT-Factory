"""Unit tests for pact.ground.settings, with the real config/books/ground_settings.json."""

from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.common.contracts.units import Seconds
from pact.common.settings_file import CardPurpose, CardValues, make_card, read_card
from pact.ground.settings import GroundSettings, read_ground_settings

BOOK = (Path(__file__).parents[3] / "config/books/ground_settings.json").read_bytes()


def values(weekday: int, reserved: int, patience: float, share: float) -> dict[str, object]:
    return {
        "max_weekday_uplink_bytes": weekday,
        "reserved_uplink_bytes": reserved,
        "command_reply_timeout": patience,
        "min_plume_in_view_share": share,
    }


def test_the_real_book_works_on_the_bench() -> None:
    card = make_card(BOOK, read_ground_settings, CardPurpose.TEST)
    read_card(card, read_ground_settings, allow_test=True)


@given(
    free=st.integers(1, 10**9),
    reserved=st.integers(0, 10**9),
    patience=st.floats(1e-9, 1e9),
    share=st.floats(1e-9, 1),
)
def test_every_value_arrives_where_it_belongs(
    free: int, reserved: int, patience: float, share: float
) -> None:
    file = CardValues(values(reserved + free, reserved, patience, share))
    assert read_ground_settings(file) == GroundSettings(
        max_weekday_uplink_bytes=reserved + free,
        reserved_uplink_bytes=reserved,
        command_reply_timeout=Seconds(patience),
        min_plume_in_view_share=share,
    )


@pytest.mark.parametrize(
    ("wrong", "said"),
    [
        (values(5, 5, 1, 1), "the reserve leaves nothing for files"),
        (values(5, -1, 1, 1), "the reserve leaves nothing for files"),
        (values(5, 1, 0, 1), "an answer takes some time"),
        (values(5, 1, 1, 0), "the share in view lies above 0 and up to 1"),
        (values(5, 1, 1, 1.01), "the share in view lies above 0 and up to 1"),
    ],
)
def test_nonsense_is_refused(wrong: dict[str, object], said: str) -> None:
    with pytest.raises(ValueError, match=f"^{said}$"):
        read_ground_settings(CardValues(wrong))
