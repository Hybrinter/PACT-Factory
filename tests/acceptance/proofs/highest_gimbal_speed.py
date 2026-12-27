"""The gimbal never gets a speed above 5 degrees per second, which is 500 steps (HAR-007)."""

from pact.flight.drivers.xdc import Command, limit_value


def prove_no_speed_is_above_5_degrees_per_second(value: int) -> None:
    """Both speeds stay from 1 to 500 steps, and change only if they were outside."""
    for command in (Command.SPEED, Command.SEARCH_SPEED):
        limited = limit_value(command, value)
        assert 1 <= limited <= 500
        assert limited == value or not 1 <= value <= 500


def prove_nothing_else_is_changed(value: int) -> None:
    """Targets and all other values pass as they are."""
    for command in Command:
        if command not in {Command.SPEED, Command.SEARCH_SPEED}:
            assert limit_value(command, value) == value
