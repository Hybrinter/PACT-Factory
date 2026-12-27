"""The program that runs `motion`: many short steps, each of which reads, decides and orders."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from pact.common.contracts.devices import Clock, Gimbal
from pact.common.contracts.health import Mode
from pact.common.contracts.messages import (
    FaultNotice,
    GroundContact,
    ModeRequest,
    MotionReport,
    PointingRequest,
)
from pact.common.contracts.units import Radians, Seconds
from pact.flight.motion.limits import Limits, Move


class Order(StrEnum):
    """What the gimbal can be told besides a `Move`. `NOTHING` leaves it alone."""

    NOTHING = "nothing"
    STOP = "stop"
    FIND_REFERENCE = "find_reference"


@dataclass(frozen=True, slots=True, kw_only=True)
class Situation:
    """All that decides what the gimbal does next.

    Attributes:
        mode: From `next_mode`.
        angle: Where the gimbal is, off nadir, or nothing if it has no reference yet.
        search_time: How long the gimbal has searched for its reference since the ground last asked
            for a mode; 0 if it has not.
        moving: Whether it is turning now, for whatever reason.
        request: The newest from the observer, or nothing if none has come.
        uptime: The present, since the computer started.
    """

    mode: Mode
    angle: Radians | None
    search_time: Seconds
    moving: bool
    request: PointingRequest | None
    uptime: Seconds


def decide(situation: Situation, limits: Limits) -> Move | Order:
    """Choose the one order for this step. This is where a wrong movement would begin.

    Args:
        situation: As just measured.
        limits: Those of the gimbal.

    Returns:
        In safe mode, `STOP` while anything moves and `NOTHING` otherwise. In the other modes,
        `FIND_REFERENCE` while the angle is unknown, and `STOP` once `longest_search` is over. With
        a known angle a stow, or what the observer wants; `STOP` if its request has expired.
    """
    raise NotImplementedError


class MotionLoop:
    """Holds the gimbal, the mode and the deadman timer between steps."""

    def __init__(self, gimbal: Gimbal, clock: Clock, limits: Limits) -> None:
        """Start in safe mode, without touching the gimbal.

        Args:
            gimbal: Nobody else may use it.
            clock: Real or simulated.
            limits: Those of `gimbal`.
        """
        raise NotImplementedError

    def step(
        self, received: Sequence[ModeRequest | GroundContact | PointingRequest | FaultNotice]
    ) -> MotionReport:
        """Do everything once. A gimbal that fails becomes a problem in the report, not an error.

        A fault, of the gimbal or from a `FaultNotice`, leads to safe mode (SAF-010). Only a
        `ModeRequest` for another mode clears it, and it returns if its cause is still there. A
        gimbal that fails to answer once is a disturbance; one that stays silent is a fault,
        and so is a search for the reference that takes longer than `longest_search`.

        Args:
            received: The messages since the last step, oldest first.

        Returns:
            The state after this step, for the observer and the courier.
        """
        raise NotImplementedError
