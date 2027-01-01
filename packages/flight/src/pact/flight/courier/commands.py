"""Deciding who on board carries out a ground message, and what to answer."""

from pact.common.contracts.commands import SendImages, UseFlightSettings
from pact.common.contracts.link import GroundMessage
from pact.common.contracts.messages import ModeRequest, ObserverCommand
from pact.common.contracts.parcels import Answer, Piece, Question


def is_repeated(message: GroundMessage, last_number: int | None) -> bool:
    """Tell whether a command has been carried out already.

    Args:
        message: Valid, with a command. A piece, question or answer may come twice without harm.
        last_number: The highest number of all commands so far, also from before a restart;
            nothing if there is none yet.

    Returns:
        True if its number is not higher. It still counts as contact, but changes nothing.
    """
    raise NotImplementedError


def route(
    message: GroundMessage,
) -> ModeRequest | ObserverCommand | UseFlightSettings | SendImages | Piece | Question | Answer:
    """Turn a message into what has to be done about it.

    Args:
        message: Valid, and not repeated if it holds a command.

    Returns:
        A `ModeRequest` for `motion`, an `ObserverCommand` for the observer, or the body itself if
        it concerns the courier.
    """
    raise NotImplementedError
