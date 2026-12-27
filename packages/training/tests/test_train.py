"""Unit tests for pact.training.train, with the real config/training.toml."""

import tomllib
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from pact.training.train import TrainingSettings, read_training_settings

FILE = Path(__file__).parents[3] / "config/training.toml"
TABLES = tomllib.loads(FILE.read_text(encoding="utf-8"))
COUNTS = st.integers(1, 10**6)


def test_the_real_file_works_for_an_experiment() -> None:
    assert read_training_settings(TABLES, allow_assumed=True).architecture
    with pytest.raises(ValueError, match="nobody has chosen"):
        read_training_settings(TABLES, allow_assumed=False)


@given(tile=COUNTS, epochs=COUNTS, batch=COUNTS, rate=st.floats(1e-9, 1), seed=st.integers())
def test_chosen_values_arrive_where_they_belong(
    tile: int, epochs: int, batch: int, rate: float, seed: int
) -> None:
    tables = {
        "architecture": "net",
        "tile_size_px": tile,
        "epochs": epochs,
        "batch_size": batch,
        "learning_rate": rate,
        "seed": seed,
    }
    assert read_training_settings(tables, allow_assumed=False) == TrainingSettings(
        architecture="net",
        tile_size=tile,
        epochs=epochs,
        batch_size=batch,
        learning_rate=rate,
        seed=seed,
    )


@pytest.mark.parametrize(
    "wrong",
    [
        {"architecture": ""},
        {"tile_size_px": 0},
        {"epochs": 0},
        {"batch_size": 0},
        {"learning_rate": 0},
        {"unknown": 1},
    ],
)
def test_nonsense_is_refused(wrong: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"nobody can train|no setting"):
        read_training_settings(TABLES | wrong, allow_assumed=True)
