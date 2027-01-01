"""Teaching a model from samples. Only this module and `export` use a training framework."""

from dataclasses import dataclass

from pact.common.contracts.units import Unitless
from pact.common.settings_file import SettingsFile
from pact.common.vision.model import Model
from pact.training.datasets import Sample


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingSettings:
    """Everything besides the samples that shapes a model.

    The values are in config/books/training_settings.json.

    Attributes:
        architecture: Which of the known network designs to use.
        tile_size: The height and width in pixels of the tiles that it learns from.
        epochs: How often it sees every sample, at most.
        batch_size: How many tiles it sees before each correction.
        learning_rate: How strongly each correction changes it.
        seed: The same one repeats a training as closely as the GPU allows.
    """

    architecture: str
    tile_size: int
    epochs: int
    batch_size: int
    learning_rate: Unitless
    seed: int

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If there is no architecture, or a number other than the seed is below 1 or,
                for the learning rate, not above 0.
        """
        counts = (self.tile_size, self.epochs, self.batch_size)
        if not self.architecture or min(counts) < 1 or not self.learning_rate > 0:
            raise ValueError(f"nobody can train with {self}")


def read_training_settings(file: SettingsFile) -> TrainingSettings:
    """Read how to train a model. `read_card` and `make_card` call this.

    Args:
        file: The values of a card. Afterwards nothing in it should be left unread.

    Returns:
        Settings that are complete and within their ranges.

    Raises:
        ValueError: If a setting is missing or out of range.
    """
    return TrainingSettings(
        architecture=file.text("architecture"),
        tile_size=file.whole("tile_size"),
        epochs=file.whole("epochs"),
        batch_size=file.whole("batch_size"),
        learning_rate=file.number("learning_rate", float),
        seed=file.whole("seed"),
    )


def train(
    name: str,
    training: tuple[Sample, ...],
    tuning: tuple[Sample, ...],
    settings: TrainingSettings,
) -> Model:
    """Train until the result on the tuning samples stops getting better.

    Args:
        name: For the new model; no other may have it.
        training: The model learns from these.
        tuning: Decide when to stop. The model does not learn from them.
        settings: Of this training.

    Returns:
        The best state that was reached, not the last one.

    Raises:
        ValueError: If a setting is out of range, or samples appear in both groups.
        RuntimeError: If the GPU library fails.
    """
    raise NotImplementedError
