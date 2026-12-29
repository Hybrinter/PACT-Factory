"""What the ground hears regularly about the whole payload.

One report holds all that the ground needs to know before it gives any order.
"""

from dataclasses import dataclass

from pact.common.contracts.commands import CommandReply
from pact.common.contracts.health import FaultKind, ObserverHealth, Problem
from pact.common.contracts.messages import MotionReport
from pact.common.contracts.units import Celsius, Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class EarlierFault:
    """One kind of fault from before the last start of `motion` (SAF-017).

    Attributes:
        kind: Reported only once, however many starts it happened in.
        start: The identifier of the last start of `motion` in which it happened.
        noticed_at: When it happened last.
        text: One sentence for the operator, from that time.
    """

    kind: FaultKind
    start: str
    noticed_at: Seconds
    text: str


@dataclass(frozen=True, slots=True, kw_only=True)
class HealthReport:
    """What the courier sends to the ground regularly, whatever the mode.

    Attributes:
        sent_at: When the courier wrote this.
        sent_at_uptime: The same moment, for finding out when something in `motion` happened.
        motion: The newest from `motion`, or nothing if it is silent. An order for another mode has
            to name its `start` and `last_fault`.
        observer: The observer's last word, or nothing if it is silent.
        earlier_faults: Each kind from all earlier starts, oldest first, until observing begins.
        started_at: When the courier started.
        software_digest: Of the software on board, or nothing if it could not be computed.
        settings_digest: Of the saved settings card, or nothing if there is none that can be used.
        last_number: The highest number of all ground messages so far, or nothing if none came.
        tested_card: The number of the message with the settings card that is being tested, or
            nothing.
        replies: The last few, oldest first, in case one was lost on its way.
        computer_temperature: The hottest part of the Jetson, or nothing if it cannot be measured.
        free_bytes: Space left on the imagery drive, with the reserved part included, or nothing if
            the drive does not answer.
        free_upload_bytes: The same for the drive that keeps files from the ground. Check it before
            a long upload.
        problems: The newest few that the courier noticed, oldest first.
    """

    sent_at: Seconds
    sent_at_uptime: Seconds
    motion: MotionReport | None
    observer: ObserverHealth | None
    earlier_faults: tuple[EarlierFault, ...]
    started_at: Seconds
    software_digest: str | None
    settings_digest: str | None
    last_number: int | None
    tested_card: int | None
    replies: tuple[CommandReply, ...]
    computer_temperature: Celsius | None
    free_bytes: int | None
    free_upload_bytes: int | None
    problems: tuple[Problem, ...]
