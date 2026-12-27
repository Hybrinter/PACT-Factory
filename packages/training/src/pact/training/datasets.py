"""Collecting labeled images, and dividing them so that a model is judged on new ones only."""

from dataclasses import dataclass
from enum import StrEnum

from pact.common.contracts.devices import Storage
from pact.common.contracts.units import Unitless
from pact.common.imaging.calibrate import Calibration
from pact.common.vision.approval import Example


class Part(StrEnum):
    """What a sample is used for. `JUDGING` stays unseen until a model is finished."""

    TRAINING = "training"
    TUNING = "tuning"
    JUDGING = "judging"


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Sample:
    """One labeled image, prepared by the same code that runs on board.

    Attributes:
        name: An `image_id`, or the name of an image from another source.
        source: Where it comes from, such as the payload or a public dataset.
        scene: Alike for all images of the same place at nearly the same time.
        example: The aligned image and its true plumes.
    """

    name: str
    source: str
    scene: str
    example: Example


@dataclass(frozen=True, slots=True, kw_only=True)
class DatasetVersion:
    """Exactly which samples a model has seen, so that a training can be repeated.

    Attributes:
        name: Identifies this selection. A changed selection gets a new one.
        parts: Each sample's name and what it is used for, in alphabetical order.
        sha256: The digest of all images and labels together, as 64 hexadecimal digits.
    """

    name: str
    parts: tuple[tuple[str, Part], ...]
    sha256: str


def load_samples(archive: Storage, calibration: Calibration, source: str) -> tuple[Sample, ...]:
    """Prepare all images that have a certain label.

    Args:
        archive: Matched pairs and labels, as the ground files them.
        calibration: For the cameras that took them.
        source: Noted in each sample.

    Returns:
        One sample for each image, by name. If several people labeled it, a pixel counts as plume
        if most of them marked it.

    Raises:
        ValueError: If a file is damaged, or a label does not fit its image.
    """
    raise NotImplementedError


def divide(samples: tuple[Sample, ...], shares: dict[Part, Unitless], seed: int) -> DatasetVersion:
    """Decide what each sample is used for.

    Args:
        samples: With different names.
        shares: How much of the whole each part should get; together 1.
        seed: The same one gives the same division.

    Returns:
        A division in which no scene appears in two parts. The shares are therefore approximate.

    Raises:
        ValueError: If the shares do not add up to 1, or there are fewer scenes than parts.
    """
    raise NotImplementedError


def mix(samples: tuple[Sample, ...], without_plumes: Unitless, seed: int) -> tuple[Sample, ...]:
    """Choose training samples so that a given share shows no plume (DAT-007).

    Args:
        samples: Only those for training.
        without_plumes: The wanted share, from 0 to 1.
        seed: The same one gives the same choice.

    Returns:
        As many as possible without using any twice, in random order.

    Raises:
        ValueError: If one of the kinds is needed but missing.
    """
    raise NotImplementedError
