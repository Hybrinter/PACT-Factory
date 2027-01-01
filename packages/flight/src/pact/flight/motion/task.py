"""What the present mode has to get done, how far it is, and whether it takes too long."""

from collections.abc import Iterator
from dataclasses import dataclass, replace

from pact.common.contracts.commands import FindReference, SlowMove, TakeRawImages
from pact.common.contracts.health import FaultKind, GimbalFault, Mode, OtherFault, Process
from pact.common.contracts.units import Radians, Seconds
from pact.common.fixed_values import (
    MAX_DIAGNOSIS_DURATION,
    MAX_GIMBAL_SEARCH_RATE,
    MAX_INITIALIZATION_DURATION,
    MAX_STOW_DURATION,
    REFERENCE_MARK_ANGLE,
    REFERENCE_MARK_ANGLE_MARGIN,
    SEARCH_LOOK_BACK_ANGLE,
)
from pact.flight.motion.limits import (
    Limits,
)
from pact.flight.motion.mode_state import ModeState
from pact.flight.motion.watch import Order


@dataclass(frozen=True, slots=True, kw_only=True)
class Task:
    """What has happened since the present mode began. Every mode begins with a new one.

    Attributes:
        search_since: When the first search was ordered, or nothing if none was or it is over.
        has_arrived: Whether the movement has ended at its target. From then on the gimbal is only
            told to stop, so that a push counts as a movement that nobody ordered.
        must_clear: Whether the gimbal still has to be told to forget its fault.
        finished: Which other processes have done their part.
        settings_digest: What the observer used when the mode began, or nothing if that is not
            known.
    """

    search_since: Seconds | None
    has_arrived: bool
    must_clear: bool
    finished: frozenset[Process]
    settings_digest: str | None


def new_task(*, must_clear: bool, settings_digest: str | None) -> Task:
    """Begin a mode, with nothing done yet.

    Args:
        must_clear: Whether the gimbal has to forget its fault before it may turn.
        settings_digest: What the observer uses, or nothing if it is silent or has no settings.

    Returns:
        A task without a search, an arrival or a finished part.
    """
    return Task(
        search_since=None,
        has_arrived=False,
        must_clear=must_clear,
        finished=frozenset(),
        settings_digest=settings_digest,
    )


_TIME_LIMITS = {
    Mode.INITIALIZATION: MAX_INITIALIZATION_DURATION,
    Mode.DIAGNOSIS: MAX_DIAGNOSIS_DURATION,
    Mode.STOW: MAX_STOW_DURATION,
}

_SILENCE = {
    Process.OBSERVER: OtherFault.OBSERVER_SILENT,
    Process.COURIER: OtherFault.COURIER_SILENT,
}


def target_of(state: ModeState, limits: Limits) -> Radians | None:
    """Say where the movement of the present mode ends.

    Args:
        state: With the mode, and the step of a diagnosis.
        limits: Those of the gimbal.

    Returns:
        A gimbal angle, or nothing if the mode has no such movement. A search has no target.
    """
    if state.mode is Mode.STOW:
        return limits.lowest
    return state.step.gimbal_angle if isinstance(state.step, SlowMove) else None


def _searches(state: ModeState) -> bool:
    """Tell whether the mode has to find an unknown position."""
    return state.mode in {Mode.STOW, Mode.INITIALIZATION} or isinstance(state.step, FindReference)


def _is_broken(state: ModeState) -> bool:
    """Tell whether a fault of the gimbal is listed."""
    return any(isinstance(fault.kind, GimbalFault) for fault in state.faults)


def may_search(state: ModeState, task: Task, uptime: Seconds, limits: Limits) -> bool:
    """Tell whether the present mode may search for the position, if it is not known.

    Args:
        state: With the mode, the step of a diagnosis and the list of faults.
        task: Of the same mode.
        uptime: The present, since the computer started.
        limits: Those of the gimbal.

    Returns:
        True only in a stow, an initialization and a diagnosis for that purpose, as long as there is
        time left for the search and no fault of the gimbal is listed.
    """
    has_time = task.search_since is None or uptime - task.search_since < limits.longest_search
    return _searches(state) and has_time and not _is_broken(state)


def which_search(task: Task, last_angle: Radians | None, uptime: Seconds) -> Order:
    """Choose which way to search now, so that the gimbal rarely touches a hard stop (SAF-009).

    Args:
        task: Of the present mode.
        last_angle: The last one that was known, perhaps from before a power cut; or nothing. It
            may be wrong, as a push can turn the cameras without power (SAF-026).
        uptime: The present, since the computer started.

    Returns:
        `LOOK_BACK` while the search is younger than 5 degrees take, if the mark is probably close
        or lies further back, as after a stow. Otherwise `FIND_REFERENCE`.
    """
    began_at = uptime if task.search_since is None else task.search_since
    is_beyond = (
        last_angle is None or last_angle <= REFERENCE_MARK_ANGLE + REFERENCE_MARK_ANGLE_MARGIN
    )
    is_short = MAX_GIMBAL_SEARCH_RATE * (uptime - began_at) < SEARCH_LOOK_BACK_ANGLE
    return Order.LOOK_BACK if is_beyond and is_short else Order.FIND_REFERENCE


def note_angles(
    task: Task,
    target: Radians | None,
    before: Radians | None,
    angle: Radians | None,
    limits: Limits,
) -> Task:
    """Find out whether the search or the movement has ended.

    Args:
        task: Of the present mode.
        target: Where the movement ends, or nothing if there is none.
        before: The angle of the answer before the newest, or nothing if it was not known.
        angle: The newest.
        limits: Those of the gimbal.

    Returns:
        A task without a search if the angle is known. It has arrived if both angles are at the
        target. One is not enough, as the gimbal may only be passing. Once it has arrived, it stays
        so.
    """
    if angle is not None:
        task = replace(task, search_since=None)
    if target is None or before is None or angle is None:
        return task
    is_there = max(abs(before - target), abs(angle - target)) <= limits.tolerance
    return replace(task, has_arrived=task.has_arrived or is_there)


def _missing(state: ModeState, task: Task) -> frozenset[Process]:
    """List the other processes that have not done their part yet."""
    parts = frozenset[Process]()
    if state.mode is Mode.INITIALIZATION:
        parts = frozenset(_SILENCE)
    elif isinstance(state.step, TakeRawImages):
        parts = frozenset({Process.OBSERVER})
    return parts - task.finished


def _is_late(state: ModeState, uptime: Seconds) -> bool:
    """Tell whether the time of the mode is up. Safe mode, standby and observing have no limit."""
    limit = _TIME_LIMITS.get(state.mode)
    return limit is not None and uptime - state.mode_since >= limit


def overdue(
    state: ModeState, task: Task, angle: Radians | None, uptime: Seconds, limits: Limits
) -> Iterator[tuple[FaultKind, str]]:
    """Find what has taken too long.

    Args:
        state: The present mode and the list of faults.
        task: Of the same mode.
        angle: From the newest answer of the gimbal, or nothing if it has no reference yet.
        uptime: The present, since the computer started.
        limits: Those of the gimbal.

    Yields:
        Each fault with a sentence for the operator. Once a fault is listed, it ends the search or
        the mode, so it does not come again.
    """
    is_late = _is_late(state, uptime)
    is_lost = angle is None and _searches(state) and not _is_broken(state)
    if is_lost and (is_late or not may_search(state, task, uptime, limits)):
        yield GimbalFault.REFERENCE_NOT_FOUND, "the search for the reference mark took too long"
    if not is_late:
        return
    if target_of(state, limits) is not None and not task.has_arrived:
        yield GimbalFault.NOT_ARRIVED, "the gimbal did not reach its target in time"
    for process in sorted(_missing(state, task)):
        yield _SILENCE[process], f"the {process} did not finish its part in time"


def is_over(
    state: ModeState, task: Task, angle: Radians | None, uptime: Seconds, limits: Limits
) -> bool:
    """Tell whether an initialization or a diagnosis is finished, or its time is up.

    Args:
        state: The present mode and the list of faults.
        task: Of the same mode.
        angle: From the newest answer of the gimbal, or nothing if it has no reference yet.
        uptime: The present, since the computer started.
        limits: Those of the gimbal.

    Returns:
        True once nothing is left to do or to wait for. False in every other mode.
    """
    if state.mode not in {Mode.INITIALIZATION, Mode.DIAGNOSIS}:
        return False
    still_searches = angle is None and may_search(state, task, uptime, limits)
    still_moves = target_of(state, limits) is not None and not task.has_arrived
    is_busy = still_searches or still_moves or bool(_missing(state, task))
    return _is_late(state, uptime) or not is_busy
