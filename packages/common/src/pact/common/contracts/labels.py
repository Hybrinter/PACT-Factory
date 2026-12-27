"""What people say an image shows. The ground writes labels, and training reads them."""

from dataclasses import dataclass

from pact.common.contracts.images import PlumeMask
from pact.common.contracts.units import Seconds


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Label:
    """One person's answer for one image.

    Attributes:
        image_id: The matched pair that was judged.
        labeled_at: Tells apart several labels for the same image.
        truth: The pixels of the aligned image that show a plume; all false if there is none.
        certain: Whether the person had no doubt. Training may leave out the others.
    """

    image_id: str
    labeled_at: Seconds
    truth: PlumeMask
    certain: bool


def write_label(label: Label) -> bytes:
    """Turn a label into a file.

    Args:
        label: For an image of any size.

    Returns:
        Bytes from which `read_label` gives back the same answer.
    """
    raise NotImplementedError


def read_label(data: bytes) -> Label:
    """Open a file made by `write_label`.

    Args:
        data: The whole content of the file.

    Returns:
        The answer, pixel by pixel as it was given.

    Raises:
        ValueError: If the file is damaged or of another kind.
    """
    raise NotImplementedError
