"""Teaching a model from samples. Only this module and `export` use a training framework."""

from dataclasses import dataclass

from pact.common.contracts.units import Unitless
from pact.common.settings_file import CardValues
from pact.common.vision.model import Model
from pact.training.datasets import Sample


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingSettings:
    """Everything besides the samples that shapes a model.

    The values are in config/books/training_settings.json.

    Attributes:
        model_architecture: Which of the known network designs to use.
        tile_size_pixels: The height and width in pixels of the tiles that it learns from.
        max_training_epochs: How often it sees every sample, at most.
        batch_size: How many tiles it sees before each correction.
        learning_rate: How strongly each correction changes it.
        random_seed: The same one repeats a training as closely as the GPU allows.
    """

    model_architecture: str
    tile_size_pixels: int
    max_training_epochs: int
    batch_size: int
    learning_rate: Unitless
    random_seed: int

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If there is no architecture, or a number other than the seed is below 1 or,
                for the learning rate, not above 0.
        """
        counts = (self.tile_size_pixels, self.max_training_epochs, self.batch_size)
        if not self.model_architecture or min(counts) < 1 or not self.learning_rate > 0:
            raise ValueError(f"nobody can train with {self}")


def read_training_settings(file: CardValues) -> TrainingSettings:
    """Read how to train a model. `read_card` and `make_card` call this.

    Args:
        file: The values of a card. Afterwards nothing in it should be left unread.

    Returns:
        Settings that are complete and within their ranges.

    Raises:
        ValueError: If a setting is missing or out of range.
    """
    return TrainingSettings(
        model_architecture=file.text("model_architecture"),
        tile_size_pixels=file.whole("tile_size_pixels"),
        max_training_epochs=file.whole("max_training_epochs"),
        batch_size=file.whole("batch_size"),
        learning_rate=file.number("learning_rate", float),
        random_seed=file.whole("random_seed"),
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
