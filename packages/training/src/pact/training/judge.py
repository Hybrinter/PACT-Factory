"""Comparing finished models by accuracy, speed and the time to upload them (TRK-002)."""

from dataclasses import dataclass

from pact.common.contracts.configuration import DetectionSettings
from pact.common.contracts.devices import Clock
from pact.common.vision.approval import Performance
from pact.common.vision.model import Model
from pact.training.datasets import Sample


@dataclass(frozen=True, slots=True, kw_only=True)
class Candidate:
    """A model that could fly.

    Attributes:
        name: That of the model.
        performance: On the judging samples. Its time counts only if measured on the Jetson.
        size: Of the exported file in bytes, which decides how long the upload takes.
    """

    name: str
    performance: Performance
    size: int


def judge_by_source(
    model: Model, judging: tuple[Sample, ...], settings: DetectionSettings, clock: Clock
) -> dict[str, Performance]:
    """Measure a model separately for each source, which shows whether it copes with new scenes.

    Args:
        model: Finished; it must never have seen these samples.
        judging: From one or more sources, each with images of both kinds.
        settings: The same that will fly.
        clock: Times each image.

    Returns:
        The results by the name of the source, by the same measure that is used on board.

    Raises:
        ValueError: If a source has no image with a plume or none without.
        RuntimeError: If the library that runs the model fails.
    """
    raise NotImplementedError


def best_tradeoffs(candidates: tuple[Candidate, ...]) -> tuple[Candidate, ...]:
    """Leave out every model that another one beats.

    Args:
        candidates: With different names, all judged on the same samples.

    Returns:
        Those for which no other is at least as good in plumes found, false alarms, time and size
        and better in one of them. Smallest file first.
    """
    raise NotImplementedError
