"""Running the whole payload against the simulated world, with the ground at the other end."""

from dataclasses import dataclass

from pact.bench.failures import Failure
from pact.bench.uploads import UploadPlan
from pact.bench.world.cameras import CameraTruth
from pact.bench.world.gimbal import Mechanics
from pact.bench.world.link import Conditions
from pact.bench.world.orbit import MountError, TrueOrbit
from pact.bench.world.scene import Scene
from pact.common.contracts.commands import Command
from pact.common.contracts.configuration import Configuration
from pact.common.contracts.health import Mode
from pact.common.contracts.units import Radians, Seconds
from pact.ground.session import GroundState


@dataclass(frozen=True, slots=True, kw_only=True)
class PlannedCommand:
    """An order that the simulated operator will give.

    Attributes:
        after: Counted from the start of the mission.
        command: The order itself.
    """

    after: Seconds
    command: Command


@dataclass(frozen=True, slots=True, kw_only=True)
class Scenario:
    """Everything that decides how a mission goes. The same scenario always gives the same result.

    Attributes:
        name: For reports.
        starts_at: In true UTC.
        duration: Of the whole mission.
        step: How much time passes between two steps of each process.
        orbit: The true one. It has to cover the whole mission.
        mount_error: How far the experiment is turned from where it should be.
        uploads: What the ground sends about the station, and what goes wrong with it.
        scene: What there is to see.
        cameras: The simulated hardware.
        mechanics: Of the gimbal.
        resting_angle: Where the gimbal truly is at the start, off nadir.
        link: Its quality.
        configuration: The settings on board.
        commands: What the ground will order.
        failures: What will go wrong.
    """

    name: str
    starts_at: Seconds
    duration: Seconds
    step: Seconds
    orbit: TrueOrbit
    mount_error: MountError
    uploads: UploadPlan
    scene: Scene
    cameras: CameraTruth
    mechanics: Mechanics
    resting_angle: Radians
    link: Conditions
    configuration: Configuration
    commands: tuple[PlannedCommand, ...]
    failures: tuple[Failure, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class Observation:
    """What an all-knowing observer saw at one moment.

    Attributes:
        elapsed: Since the start of the mission.
        mode: As `motion` reported it, or nothing while it is not running.
        true_angle: The real off-nadir angle, whatever the encoder said.
        images_taken: How many matched pairs so far.
        stop_contacts: How often the gimbal hit a hard stop so far, except while searching for its
            reference.
    """

    elapsed: Seconds
    mode: Mode | None
    true_angle: Radians
    images_taken: int
    stop_contacts: int


@dataclass(frozen=True, slots=True, kw_only=True)
class Recording:
    """How a mission went.

    Attributes:
        scenario: What was run.
        observations: One for each step, in order.
        ground: What the ground knew at the end.
    """

    scenario: Scenario
    observations: tuple[Observation, ...]
    ground: GroundState


def run_mission(scenario: Scenario) -> Recording:
    """Let the flight processes, the ground and the world take turns until the time is over.

    Args:
        scenario: Any that is consistent.

    Returns:
        The full record. A failure of the payload is part of it, not an error.

    Raises:
        ValueError: If the scenario contradicts itself, for example with a step of 0, or leaves the
            replayed period.
    """
    raise NotImplementedError
