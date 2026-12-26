"""Cutting an image into the tiles that the model expects, and putting its scores together."""

from pact.common.contracts.images import ImagePixels


def cut_tiles(image: ImagePixels, tile_size: int, overlap: int) -> ImagePixels:
    """Cover an image completely with square tiles, row by row from the upper left.

    Args:
        image: Values by row, column and channel, from `align`.
        tile_size: The height and width of a tile in pixels.
        overlap: By how many pixels neighbors overlap; from 0 to below `tile_size`. The last tile
            of a row or column may overlap more, so that it ends at the edge.

    Returns:
        Values by tile, row, column and channel.

    Raises:
        ValueError: If the image is smaller than one tile, or `overlap` is out of range.
    """
    raise NotImplementedError


def join_scores(scores: ImagePixels, height: int, width: int, overlap: int) -> ImagePixels:
    """Undo `cut_tiles` for the output of the model.

    Args:
        scores: From 0 to 1 by tile, row and column, in the order of `cut_tiles`.
        height: Rows of the original image.
        width: Columns of the original image.
        overlap: As given to `cut_tiles`.

    Returns:
        Scores by row and column of the original image; the mean where tiles overlap.

    Raises:
        ValueError: If the number of tiles does not fit the image.
    """
    raise NotImplementedError
