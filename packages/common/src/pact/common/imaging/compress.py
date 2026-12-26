"""Making matched pairs smaller: without any loss to keep them, without visible loss to send them.

Both kinds hold the unprocessed frames, so that better calibration can still be applied later.
"""

from pact.common.contracts.images import MatchedPair


def compress_for_storage(pair: MatchedPair) -> bytes:
    """Shrink a pair without changing a single count (DAT-002).

    Args:
        pair: As the cameras delivered it.

    Returns:
        A file from which `decompress` restores the pair exactly.
    """
    raise NotImplementedError


def compress_for_downlink(pair: MatchedPair) -> bytes:
    """Shrink a pair as far as possible without visible loss (DAT-002).

    Args:
        pair: As the cameras delivered it.

    Returns:
        A file from which `decompress` restores a pair that differs less than the cameras' noise.
    """
    raise NotImplementedError


def decompress(data: bytes) -> MatchedPair:
    """Open a file of either kind.

    Args:
        data: The whole content of the file.

    Returns:
        The pair, with the details of both frames as they were.

    Raises:
        ValueError: If the file is damaged or of another kind.
    """
    raise NotImplementedError
