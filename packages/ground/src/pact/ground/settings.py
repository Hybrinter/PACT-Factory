"""The settings of the ground. Their values are in config/books/ground_settings.json alone."""

from dataclasses import dataclass

from pact.common.contracts.units import Seconds, Unitless
from pact.common.settings_file import CardValues


@dataclass(frozen=True, slots=True, kw_only=True)
class GroundSettings:
    """What the ground may use, how long it waits, and what it aims for.

    Attributes:
        max_weekday_uplink_bytes: All that may go up on one weekday (DAT-001).
        reserved_uplink_bytes: How much of that stays free for commands and orbit data; less than
            all.
        command_reply_timeout: How long the answer to a command may take before it counts as lost.
        min_plume_in_view_share: For how much of the time a plume has to stay in view, above 0 and
            up to 1 (TRK-001).
    """

    max_weekday_uplink_bytes: int
    reserved_uplink_bytes: int
    command_reply_timeout: Seconds
    min_plume_in_view_share: Unitless

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        if not 0 <= self.reserved_uplink_bytes < self.max_weekday_uplink_bytes:
            raise ValueError("the reserve leaves nothing for files")
        if not float(self.command_reply_timeout) > 0:
            raise ValueError("an answer takes some time")
        if not 0 < self.min_plume_in_view_share <= 1:
            raise ValueError("the share in view lies above 0 and up to 1")


def read_ground_settings(file: CardValues) -> GroundSettings:
    """Read what the ground works with. `read_card` and `make_card` call this.

    Args:
        file: The values of a card. Afterwards nothing in it should be left unread.

    Returns:
        Settings that are complete and within their ranges.

    Raises:
        ValueError: If a setting is missing or out of range.
    """
    return GroundSettings(
        max_weekday_uplink_bytes=file.whole("max_weekday_uplink_bytes"),
        reserved_uplink_bytes=file.whole("reserved_uplink_bytes"),
        command_reply_timeout=file.number("command_reply_timeout", Seconds),
        min_plume_in_view_share=file.number("min_plume_in_view_share", float),
    )
