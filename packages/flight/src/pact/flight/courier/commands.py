"""Deciding who on board carries out a ground message, and what to answer."""

from dataclasses import dataclass

from pact.common.contracts.commands import CommandReply, SendImages
from pact.common.contracts.health import Mode
from pact.common.contracts.link import GroundMessage
from pact.common.contracts.messages import ModeRequest, MotionReport, ObserverCommand
from pact.common.contracts.transfers import Announcement, Chunk, Receipt


@dataclass(frozen=True, slots=True, kw_only=True)
class WaitingRequest:
    """A mode request that `motion` has not answered yet.

    Attributes:
        number: That of the ground message.
        mode: What the ground asked for.
    """

    number: int
    mode: Mode


def is_repeated(message: GroundMessage, last_number: int | None) -> bool:
    """Tell whether a message has been dealt with already.

    Args:
        message: Valid, as it arrived.
        last_number: The highest number so far, also from before a restart; nothing if there is
            none yet.

    Returns:
        True if its number is not higher. It still counts as contact, but changes nothing.
    """
    raise NotImplementedError


def route(
    message: GroundMessage,
) -> ModeRequest | ObserverCommand | SendImages | Announcement | Chunk | Receipt:
    """Turn a message into what has to be done about it.

    Args:
        message: Valid and not repeated.

    Returns:
        A `ModeRequest` for `motion`, an `ObserverCommand` for the observer, or the body itself if
        it concerns the courier.
    """
    raise NotImplementedError


def reply_from_motion(waiting: WaitingRequest, report: MotionReport) -> CommandReply | None:
    """Look in a report for the answer to a mode request.

    Args:
        waiting: The request in question.
        report: The newest from `motion`.

    Returns:
        The reply for the ground, or nothing if `motion` has not handled the request yet.
    """
    raise NotImplementedError
