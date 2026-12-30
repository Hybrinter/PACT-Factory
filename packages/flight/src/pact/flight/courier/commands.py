"""Deciding who on board carries out a ground message, and what to answer."""

from pact.common.contracts.commands import SendImages, UseConfiguration
from pact.common.contracts.link import GroundMessage
from pact.common.contracts.messages import ModeRequest, ObserverCommand
from pact.common.contracts.transfers import Announcement, Chunk, Receipt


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
) -> ModeRequest | ObserverCommand | UseConfiguration | SendImages | Announcement | Chunk | Receipt:
    """Turn a message into what has to be done about it.

    Args:
        message: Valid and not repeated.

    Returns:
        A `ModeRequest` for `motion`, an `ObserverCommand` for the observer, or the body itself if
        it concerns the courier.
    """
    raise NotImplementedError
