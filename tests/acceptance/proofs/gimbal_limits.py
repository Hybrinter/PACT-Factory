"""Every order stays in the range, and is slow enough near its ends to stop in time.

The range, the tolerance and the time are invented for these proofs. The real ones are not measured.

Claims about the angle try every step of the encoder from -5 to 95 degrees, because claims about all
decimal numbers cannot be finished in time. Between two steps the rate changes evenly.

That a stage which obeys late really stops in time does not follow from one order. A simulation in
`packages/flight/tests/test_limits.py` tests it.
"""

import math

from pact.common.contracts.units import Radians, RadiansPerSecond, Seconds
from pact.flight.motion.limits import Limits, Move, limit_move
from pact.flight.motion.stow import is_at_stow, plan_stow

ANGLES = tuple(Radians(count * math.tau / 129_600) for count in range(-1_800, 34_201))
LOWEST, MIDDLE, HIGHEST = (Radians(math.radians(degrees)) for degrees in (1, 45, 88))
TOLERANCE = Radians(0.001)
BRAKING_TIME = Seconds(0.25)
LIMITS = Limits(
    lowest=LOWEST,
    highest=HIGHEST,
    tolerance=TOLERANCE,
    braking_time=BRAKING_TIME,
    longest_search=Seconds(100.0),
)
FASTEST = RadiansPerSecond(0.05)
STOW_RATE = RadiansPerSecond(math.radians(2))
NO_RATE = RadiansPerSecond(0.0)
ROUNDING = Radians(1e-9)


def order(
    target: Radians,
    angle: Radians,
    rate: RadiansPerSecond = FASTEST,
    highest_rate: RadiansPerSecond = FASTEST,
) -> Move | None:
    return limit_move(Move(gimbal_angle=target, rate=rate), angle, highest_rate, LIMITS)


def leaves_four_times_the_way(move: Move, angle: Radians) -> bool:
    room = max(Radians(0.0), min(angle - LOWEST, HIGHEST - angle))
    return move.rate * BRAKING_TIME * 4 <= room + TOLERANCE + ROUNDING


def prove_every_target_is_in_the_range(target: Radians) -> None:
    move = order(target, MIDDLE)
    if not math.isfinite(target):
        assert move is None
        return
    assert move is not None
    assert LOWEST <= move.gimbal_angle <= HIGHEST
    assert move.gimbal_angle == target or not LOWEST <= target <= HIGHEST


def prove_no_rate_is_above_the_wanted_one(rate: RadiansPerSecond) -> None:
    move = order(HIGHEST, MIDDLE, rate=rate)
    if not 0 < float(rate) < math.inf:
        assert move is None
        return
    assert move is not None
    assert move.rate == min(rate, FASTEST)


def prove_no_rate_is_above_that_of_the_mode(highest_rate: RadiansPerSecond) -> None:
    move = order(HIGHEST, MIDDLE, highest_rate=highest_rate)
    if not 0 < float(highest_rate) < math.inf:
        assert move is None
        return
    assert move is not None
    assert move.rate == min(highest_rate, FASTEST)


def prove_every_rate_leaves_four_times_the_way_to_stop() -> None:
    for angle in ANGLES:
        for target in (LOWEST, angle, HIGHEST):
            move = order(target, angle)
            assert move is not None
            assert NO_RATE < move.rate <= FASTEST
            assert leaves_four_times_the_way(move, angle)


def prove_nothing_moves_from_an_unknown_angle() -> None:
    for angle in (Radians(math.nan), Radians(math.inf), Radians(-math.inf)):
        assert order(HIGHEST, angle) is None
        assert plan_stow(angle, LIMITS) is None
        assert not is_at_stow(angle, LIMITS)


def prove_a_stow_heads_for_the_lowest_angle_and_arrives_only_there() -> None:
    for angle in ANGLES:
        move = plan_stow(angle, LIMITS)
        assert move is not None
        assert move.gimbal_angle == LOWEST
        assert NO_RATE < move.rate <= STOW_RATE
        assert leaves_four_times_the_way(move, angle)
        is_near_an_end = not Radians(0.07) < angle < Radians(1.47)
        assert move.rate == STOW_RATE or is_near_an_end
        is_there = LOWEST - TOLERANCE <= angle <= LOWEST + TOLERANCE
        assert is_at_stow(angle, LIMITS) == is_there
