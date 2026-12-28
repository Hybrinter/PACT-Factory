"""Giving orders to the payload and keeping track of what became of each."""

from dataclasses import dataclass

from pact.common.contracts.commands import Command, CommandReply
from pact.common.contracts.health_report import HealthReport
from pact.common.contracts.units import Seconds


@dataclass(frozen=True, slots=True, kw_only=True)
class SentCommand:
    """An order that has gone up.

    Attributes:
        number: That of the message which held it.
        sent_at: By the clock on the ground.
        command: The order itself.
        reply: The payload's answer, or nothing while none has come.
    """

    number: int
    sent_at: Seconds
    command: Command
    reply: CommandReply | None


def warnings_before(command: Command, health: HealthReport | None) -> tuple[str, ...]:
    """Tell the operator what may surprise them, before a command goes up.

    Args:
        command: About to be sent.
        health: The newest report, or nothing if none has come.

    Returns:
        One sentence for each concern, such as a stow that first has to search for the gimbal's
        reference, or a mode that would clear a fault; empty if there is none. Warnings never
        keep a command from being sent.
    """
    raise NotImplementedError


def unanswered(
    sent: tuple[SentCommand, ...], moment: Seconds, patience: Seconds
) -> tuple[SentCommand, ...]:
    """Find commands that may have been lost, so that they can be sent again.

    Args:
        sent: All orders so far.
        moment: The present, by the clock on the ground.
        patience: How long an answer may take.

    Returns:
        Those that waited longer than that, oldest first.
    """
    raise NotImplementedError
