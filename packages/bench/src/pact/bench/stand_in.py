"""A model that needs no training, so that the bench can run before a real one exists."""

from typing import override

from pact.common.contracts.images import ImagePixels
from pact.common.vision.model import Model, ModelDetails


class BrightnessModel(Model):
    """Takes everything that stands out in SWIR for a plume. Good enough for simulated scenes."""

    def __init__(self, tile_size: int) -> None:
        """Prepare the model. It has nothing to load.

        Args:
            tile_size: The height and width in pixels of the tiles to expect.
        """
        raise NotImplementedError

    @property
    @override
    def details(self) -> ModelDetails:
        raise NotImplementedError

    @override
    def score(self, tiles: ImagePixels) -> ImagePixels:
        raise NotImplementedError
