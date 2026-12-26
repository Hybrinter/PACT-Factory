"""What a plume model is to the rest of the software, whichever library runs it."""

from dataclasses import dataclass
from typing import Protocol

from pact.common.contracts.images import ImagePixels


@dataclass(frozen=True, slots=True, kw_only=True)
class ModelDetails:
    """What has to be known about a model to use it.

    Attributes:
        name: As in the announcement of its transfer. Each trained model gets a new one.
        tile_size: The height and width in pixels of the tiles it expects.
        sha256: The digest of its file, as 64 hexadecimal digits in lower case.
    """

    name: str
    tile_size: int
    sha256: str


class Model(Protocol):
    """A model that is loaded and ready."""

    @property
    def details(self) -> ModelDetails:
        """Which model this is, and the tiles it expects."""

    def score(self, tiles: ImagePixels) -> ImagePixels:
        """Say for each pixel how likely it shows a plume.

        Args:
            tiles: Values by tile, row, column and channel. The channels are those of `align`.

        Returns:
            Scores from 0 to 1 by tile, row and column.

        Raises:
            ValueError: If the tiles have another size than the model expects.
            RuntimeError: If the library that runs the model fails.
        """
