"""Teaching a model from samples. Only this module and `export` use a training framework."""

from dataclasses import dataclass

from pact.common.contracts.units import Unitless
from pact.common.vision.model import Model
from pact.training.datasets import Sample


@dataclass(frozen=True, slots=True, kw_only=True)
class TrainingSettings:
    """Everything besides the samples that shapes a model.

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
