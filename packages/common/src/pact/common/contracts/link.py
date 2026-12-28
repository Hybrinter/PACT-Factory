"""The envelopes that travel between the payload and the ground, and their form as bytes.

This is our own format. How the carrier transports it is confidential and kept elsewhere.
The checksum finds damage, not forgery: keeping strangers out is not the task of this format.
"""

from dataclasses import dataclass

from pact.common.contracts.commands import Command, CommandReply
from pact.common.contracts.health_report import HealthReport
from pact.common.contracts.images import ImageRecord
from pact.common.contracts.messages import EncounterReport
from pact.common.contracts.transfers import Announcement, Chunk, Receipt
from pact.common.contracts.units import Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class GroundMessage:
    """Anything that goes up.

    Attributes:
        number: Grows with each new message. The payload carries out no number twice, so that a
            repeated message does no harm.
        sent_at: By the clock on the ground.
        body: A command, or a part of a transfer.
    """

    number: int
    sent_at: Seconds
    body: Command | Announcement | Chunk | Receipt


@dataclass(frozen=True, slots=True, kw_only=True)
class PayloadMessage:
    """Anything that comes down.

    Attributes:
        number: Grows with each new message, so that the ground notices gaps.
        sent_at: By the clock on board.
        body: A reply, a report or a part of a transfer. An image's record comes before its file.
    """

    number: int
    sent_at: Seconds
    body: (
        CommandReply | HealthReport | EncounterReport | ImageRecord | Announcement | Chunk | Receipt
    )


def write_message(message: GroundMessage | PayloadMessage) -> bytes:
    """Turn an envelope into bytes, with a checksum that reveals damage.

    Args:
        message: For either direction.

    Returns:
        Bytes from which the matching read function gives back an equal envelope.
    """
    raise NotImplementedError


def read_ground_message(data: bytes) -> GroundMessage:
    """Check and take apart what arrived on board. Whatever passes is a valid ground message.

    Args:
        data: One whole envelope, exactly as received.

    Returns:
        The envelope, with every field present and of the right type.

    Raises:
        ValueError: If the checksum is wrong, the content is unknown or it is meant for the ground.
    """
    raise NotImplementedError


def read_payload_message(data: bytes) -> PayloadMessage:
    """Check and take apart what arrived on the ground.

    Args:
        data: One whole envelope, exactly as received.

    Returns:
        The envelope, with every field present and of the right type.

    Raises:
        ValueError: If the checksum is wrong, the content is unknown or it is meant for the payload.
    """
    raise NotImplementedError
