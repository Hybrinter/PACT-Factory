"""The settings of the ground. The values are in config/ground.toml and nowhere else."""

from collections.abc import Mapping
from dataclasses import dataclass

from pact.common.contracts.units import Seconds, Unitless
from pact.common.settings_file import SettingsFile


@dataclass(frozen=True, slots=True, kw_only=True)
class GroundSettings:
    """What the ground may use, how long it waits, and what it aims for.

    Attributes:
        weekday_bytes: All that may go up on one weekday (DAT-001).
        reserved_bytes: How much of that stays free for commands and orbit data; less than all.
        patience: How long the answer to a command may take before it counts as lost.
        share_in_view: For how much of the time a plume has to stay in view, above 0 and up to 1
            (TRK-001).
    """

    weekday_bytes: int
    reserved_bytes: int
    patience: Seconds
    share_in_view: Unitless

    def __post_init__(self) -> None:
        """Refuse what makes no sense.

        Raises:
            ValueError: If a value is outside the range that its description gives.
        """
        if not 0 <= self.reserved_bytes < self.weekday_bytes:
            raise ValueError("the reserve leaves nothing for files")
        if not float(self.patience) > 0:
            raise ValueError("an answer takes some time")
        if not 0 < self.share_in_view <= 1:
            raise ValueError("the share in view lies above 0 and up to 1")


def read_ground_settings(tables: Mapping[str, object], *, allow_assumed: bool) -> GroundSettings:
    """Read what the ground works with.

    Args:
        tables: What `tomllib` made of config/ground.toml.
        allow_assumed: Whether guesses will do, as on the bench. Never for the mission.

    Returns:
        Settings that are complete and within their ranges.

    Raises:
        ValueError: If a setting is missing, unknown, undecided or out of range.
    """
    file = SettingsFile(tables, allow_assumed=allow_assumed)
    settings = GroundSettings(
        weekday_bytes=file.whole("uplink.weekday_bytes"),
        reserved_bytes=file.whole("uplink.reserved_bytes"),
        patience=file.number("commands.patience_s", Seconds),
        share_in_view=file.number("success.share_in_view", float),
    )
    file.finish()
    return settings
