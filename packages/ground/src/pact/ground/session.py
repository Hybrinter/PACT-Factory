"""The ground's end of the link: sends commands and files, and files away what comes down."""

from dataclasses import dataclass

from pact.common.contracts.commands import Command
from pact.common.contracts.devices import Clock, Link, Storage
from pact.common.contracts.health_report import HealthReport
from pact.common.contracts.messages import EncounterReport
from pact.common.contracts.transfers import Content
from pact.ground.catalogue import Entry
from pact.ground.commands import SentCommand


@dataclass(frozen=True, slots=True, kw_only=True)
class GroundState:
    """All that the ground knows.

    Attributes:
        commands: Every order so far with its reply, oldest first.
        health: The newest report, or nothing if none has come.
        catalogue: Every image that the payload has reported.
        encounters: Every report, oldest first.
    """

    commands: tuple[SentCommand, ...]
    health: HealthReport | None
    catalogue: tuple[Entry, ...]
    encounters: tuple[EncounterReport, ...]


class GroundSession:
    """Holds the link, the archive and all transfers between steps."""

    def __init__(self, link: Link, clock: Clock, archive: Storage) -> None:
        """Pick up where the last session ended, so that no message number is used twice.

        Args:
            link: The ground's end.
            clock: Real or simulated.
            archive: Keeps everything that came down, and what was sent.

        Raises:
            DeviceError: If the archive cannot be read.
            ValueError: If something in it is damaged.
        """
        raise NotImplementedError

    def state(self) -> GroundState:
        """Give an overview for the operator or a test.

        Returns:
            Everything up to the last step.
        """
        raise NotImplementedError

    def command(self, command: Command) -> int:
        """Queue an order for the next step. It goes before all files.

        Args:
            command: Any that the payload knows.

        Returns:
            The number under which its reply will appear.
        """
        raise NotImplementedError

    def upload(self, content: Content, name: str, data: bytes) -> str:
        """Queue a file. It may take many days.

        Args:
            content: What the file is for; images and logs only come down.
            name: By which a later command can refer to it.
            data: The whole file.

        Returns:
            The transfer's id.

        Raises:
            ValueError: If the file is empty, or of a kind that only comes down.
        """
        raise NotImplementedError

    def step(self) -> None:
        """Read everything that has arrived, answer with receipts, and send what the budget allows.

        A damaged message is dropped, because the payload will send its content again.

        Raises:
            DeviceError: If the link or the archive fails.
        """
        raise NotImplementedError
