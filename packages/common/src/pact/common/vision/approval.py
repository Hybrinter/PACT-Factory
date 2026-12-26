"""Deciding whether a model may fly, by the same test in training and on board."""

from collections.abc import Sequence
from dataclasses import dataclass

from pact.common.contracts.configuration import DetectionSettings
from pact.common.contracts.devices import Clock
from pact.common.contracts.images import ImagePixels, PlumeMask
from pact.common.contracts.units import Seconds, Unitless
from pact.common.vision.model import Model


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Example:
    """An image for which people have marked the right answer.

    Attributes:
        image: Four channels, from `align`.
        truth: The pixels that do show a plume.
    """

    image: ImagePixels
    truth: PlumeMask


@dataclass(frozen=True, slots=True, kw_only=True)
class Performance:
    """How a model did on a set of examples.

    Attributes:
        plumes_found: The share of real plumes that it detected, from 0 to 1.
        false_alarms: The share of images without a plume in which it saw one, from 0 to 1.
        longest_time: What the slowest image took, from cutting tiles to finding plumes.
    """

    plumes_found: Unitless
    false_alarms: Unitless
    longest_time: Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class Requirements:
    """What a model has to reach before it may fly.

    Attributes:
        least_plumes_found: From 0 to 1.
        most_false_alarms: From 0 to 1.
        time_limit: For the slowest image, on the computer that flies.
    """

    least_plumes_found: Unitless
    most_false_alarms: Unitless
    time_limit: Seconds


def measure_performance(
    model: Model, examples: Sequence[Example], settings: DetectionSettings, clock: Clock
) -> Performance:
    """Run a model on examples and compare its plumes with the truth.

    Args:
        model: Loaded and ready.
        examples: Must include images with plumes and images without.
        settings: The same that will fly.
        clock: Times each image.

    Returns:
        The results over all examples. Times count only if measured on the computer that flies.

    Raises:
        ValueError: If one of the two kinds of image is missing.
        RuntimeError: If the library that runs the model fails.
    """
    raise NotImplementedError


def may_fly(performance: Performance, requirements: Requirements) -> bool:
    """Compare a model's results with what is required.

    Args:
        performance: From `measure_performance`.
        requirements: The limits; reaching one exactly is enough.

    Returns:
        True only if every requirement is met.
    """
    raise NotImplementedError
