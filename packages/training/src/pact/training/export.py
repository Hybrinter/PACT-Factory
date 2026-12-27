"""Turning a trained model into the file that flies, and proving that it still does the same."""

from dataclasses import dataclass

from pact.common.contracts.images import ImagePixels
from pact.common.contracts.units import Unitless
from pact.common.vision.model import Model, ModelDetails


@dataclass(frozen=True, slots=True, kw_only=True)
class ExportedModel:
    """What is uploaded to the payload, together with its description.

    Attributes:
        details: The name, tile size and digest of the file.
        data: The whole file. Its format depends on what will run the model on the Jetson, which
            has not been chosen yet.
    """

    details: ModelDetails
    data: bytes


def export_model(model: Model) -> ExportedModel:
    """Convert a trained model and shrink it as far as its results allow.

    Args:
        model: From `train`.

    Returns:
        The file and its details, under the same name.

    Raises:
        ValueError: If the model uses something that the format does not know.
    """
    raise NotImplementedError


def largest_difference(trained: Model, exported: Model, tiles: ImagePixels) -> Unitless:
    """Compare the scores of both versions, pixel by pixel.

    Args:
        trained: Before the conversion.
        exported: The file, loaded again.
        tiles: Values by tile, row, column and channel, best from real images.

    Returns:
        The greatest difference between two scores, from 0 to 1. Conversion alone gives nearly 0.

    Raises:
        ValueError: If the two expect tiles of different sizes.
        RuntimeError: If a library that runs one of them fails.
    """
    raise NotImplementedError
