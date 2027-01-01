"""Unit tests for pact.training.train, with the real config/books/training_settings.json."""

import json
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.common.settings_file import CardPurpose, CardValues, make_card, read_card
from pact.training.train import TrainingSettings, read_training_settings

BOOK = (Path(__file__).parents[3] / "config/books/training_settings.json").read_bytes()
CARD = make_card(BOOK, read_training_settings, CardPurpose.TEST)
COUNTS = st.integers(1, 10**6)


def test_the_real_book_works_for_an_experiment() -> None:
    assert read_card(CARD, read_training_settings, allow_test=True).model_architecture


@given(tile=COUNTS, epochs=COUNTS, batch=COUNTS, rate=st.floats(1e-9, 1), seed=st.integers())
def test_values_arrive_where_they_belong(
    tile: int, epochs: int, batch: int, rate: float, seed: int
) -> None:
    values: dict[str, object] = {
        "model_architecture": "net",
        "tile_size_pixels": tile,
        "max_training_epochs": epochs,
        "batch_size": batch,
        "learning_rate": rate,
        "random_seed": seed,
    }
    assert read_training_settings(CardValues(values)) == TrainingSettings(
        model_architecture="net",
        tile_size_pixels=tile,
        max_training_epochs=epochs,
        batch_size=batch,
        learning_rate=rate,
        random_seed=seed,
    )


@pytest.mark.parametrize(
    "wrong",
    [
        {"model_architecture": ""},
        {"tile_size_pixels": 0},
        {"max_training_epochs": 0},
        {"batch_size": 0},
        {"learning_rate": 0},
    ],
)
def test_nonsense_is_refused(wrong: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="nobody can train"):
        read_training_settings(CardValues(json.loads(CARD)["settings"] | wrong))
