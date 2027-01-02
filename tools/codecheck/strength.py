"""Find functions whose tests would not notice if they were wrong.

    python tools/codecheck/strength.py [ROOT]
        --since COMMIT    Only what changed since then, and what imports that.
        --jobs N          How many processes to use.
        --patience SECONDS
                          How long a fault may hold up the tests before it counts as a hang.
        --shard K/N       Judge only the K-th of N shares of the functions. Together, N runs judge
                          all of them, and each still runs every test.

It breaks each function on purpose, one small fault at a time, and runs the tests that reach it.

PROPERTY  Every public function has a Hypothesis test that tries at least 10 different inputs
          and fails when the body is replaced by a plain `return`. If all inputs are enums or
          booleans, tests that try every combination will do.
FAULTS    The tests notice at least 80% of the faults (one may always go unnoticed), and every
          removed `raise`.
RAISES    Every error that a docstring promises is seen in a test, and no public function lets
          out an error that it does not promise.
RECUR     No function is called again while it is still running.
STATE     The tests still pass afterwards, so no fault left anything behind.

The exit code is 0 when nothing was found, 1 when something was, and 2 when the check could not be
done.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace
from multiprocessing.connection import wait
from multiprocessing.context import SpawnContext
from pathlib import Path
from typing import TYPE_CHECKING

# `python -P` leaves out this file's own directory, so that nothing there can hide a library.
sys.path.append(str(Path(__file__).resolve().parents[1]))

import ast

from codecheck import errors, faults, scope, worker
from codecheck.rules import Finding

if TYPE_CHECKING:
    from collections.abc import Iterable
    from multiprocessing.connection import Connection
    from multiprocessing.context import SpawnProcess

LEAST_INPUTS = worker.MOST_INPUTS
MOST_UNNOTICED = 0.2
LOG_TAIL = 1500
SHARD_TARGET = 15 * 60
SLOW_TEST = 10
SPAWN = SpawnContext()

type Plan = list[tuple[faults.Target, list[faults.Fault]]]


class CannotJudgeError(Exception):
    """The check could not be done, for the reason given."""


@dataclass
class Runner:
    """One worker process, and what it still has to do."""

    job: worker.Job
    process: SpawnProcess
    pipe: Connection
    running: worker.Begun | None = None
    begun: float = 0.0
    done: bool = False
    phase: str = "preparation"
    since: float = field(default_factory=time.monotonic)
    test: str = ""
    test_since: float = 0.0
    replacement: bool = False

    def advance(self, outcome: Outcome, phase: str, now: float) -> None:
        """Charge elapsed worker time to the phase just finished."""
        elapsed = now - self.since
        outcome.phases[self.phase] += elapsed
        if self.replacement and self.phase in {"preparation", "baseline"}:
            outcome.overhead += elapsed
        self.phase, self.since, self.test = phase, now, ""

    def status(self, now: float) -> str:
        """Identify work still in flight when a job is interrupted."""
        if self.running:
            return f"fault {self.running.number} {self.running.function} {now - self.begun:.1f}s"
        phase = f"{self.phase} {now - self.since:.1f}s"
        return f"{phase}, current {now - self.test_since:.1f}s {self.test}" if self.test else phase


@dataclass
class Outcome:
    """What all workers found."""

    pending: list[int] = field(default_factory=list[int])
    facts: list[worker.Fact] = field(default_factory=list[worker.Fact])
    ran: set[str] = field(default_factory=set[str])
    seconds: float = 0.0
    results: dict[int, worker.Result] = field(default_factory=dict[int, worker.Result])
    stuck: list[int] = field(default_factory=list[int])  # faults that hung or crashed the tests
    spoiled: str = ""
    phases: defaultdict[str, float] = field(default_factory=lambda: defaultdict(float))
    slow: defaultdict[str, float] = field(default_factory=lambda: defaultdict(float))
    functions: defaultdict[str, float] = field(default_factory=lambda: defaultdict(float))
    pairs: defaultdict[str, float] = field(default_factory=lambda: defaultdict(float))
    overhead: float = 0.0

    def report(self) -> None:
        """Show totals across concurrent workers and the largest contributors."""
        phases = ", ".join(
            f"{phase} {self.phases[phase]:.1f}s"
            for phase in ("preparation", "baseline", "mutation", "STATE")
        )
        print(
            f"note: worker totals: {phases}; {len(self.stuck)} replacements "
            f"({self.overhead:.1f}s repeated preparation and baseline included)",
            flush=True,
        )
        if max(self.slow.values(), default=0) > SLOW_TEST:
            print("note: traced test over 10s; confirm with pytest --durations=10", flush=True)
        for label, costs in (
            ("baseline max", self.slow),
            ("fault time", self.functions),
            ("mutation tests", self.pairs),
        ):
            for name, seconds in sorted(costs.items(), key=lambda pair: -pair[1])[:3]:
                print(f"note: {label} {seconds:.3f}s {name}", flush=True)


# --- Running the workers ----------------------------------------------------------------------


def start(job: worker.Job) -> Runner:
    """Start one worker."""
    ours, theirs = SPAWN.Pipe()
    process = SPAWN.Process(target=worker.work, args=(job, theirs), daemon=True)
    process.start()
    theirs.close()
    return Runner(job, process, ours)


def listen(runner: Runner, outcome: Outcome) -> None:
    """Take in one message of a worker."""
    message: worker.Message = runner.pipe.recv()
    now = time.monotonic()
    match message:
        case worker.Testing():
            if runner.phase == "preparation":
                runner.advance(outcome, "baseline", now)
            runner.test, runner.test_since = message.name, now
        case worker.Broken():
            raise CannotJudgeError(f"{message.test} fails before anything is broken\n{message.why}")
        case worker.Baseline():
            runner.advance(outcome, "mutation", now)
            for name, seconds in message.durations.items():
                outcome.slow[name] = max(outcome.slow[name], seconds)
            outcome.facts, outcome.ran = message.facts, message.ran
            outcome.seconds = max(outcome.seconds, message.seconds)
        case worker.Begun():
            runner.running, runner.begun = message, now
        case worker.Result():
            if runner.running:
                function = runner.running.function
                outcome.functions[function] += now - runner.begun
                for name, seconds in message.durations.items():
                    outcome.pairs[f"{function} / {name}"] += seconds
            runner.running = None
            outcome.results[message.number] = replace(message, durations={})
        case worker.Done():
            outcome.phases["STATE"] += now - runner.since
            runner.done = True
            outcome.spoiled = outcome.spoiled or message.spoiled
    if isinstance(message, worker.Baseline | worker.Result):
        if not outcome.pending:
            runner.advance(outcome, "STATE", now)
        runner.pipe.send(outcome.pending.pop() if outcome.pending else None)


def restart(runner: Runner, outcome: Outcome) -> Runner:
    """Replace a worker that hangs or died on a fault, which counts as noticing the fault."""
    runner.process.kill()
    runner.process.join()
    runner.pipe.close()
    if runner.running is None:
        log = runner.job.log.read_text(encoding="utf-8", errors="replace")
        reason = "the tests ended early, as if one of them stops the program"
        raise CannotJudgeError(f"{reason}\n{log[-LOG_TAIL:]}")
    number = runner.running.number
    now = time.monotonic()
    outcome.functions[runner.running.function] += now - runner.begun
    outcome.phases["mutation"] += now - runner.since
    print(f"strength: hang or crash, replacing worker: {runner.status(now)}", flush=True)
    outcome.stuck.append(number)
    text = "made the tests hang or crash"
    outcome.results[number] = worker.Result(number, text=text, caught=True, by_property=True)
    return replace(start(runner.job), replacement=True)


def run(job: worker.Job, jobs: int) -> Outcome:
    """Try every fault of a job, shared out over some processes."""
    # Workers ask for another fault as soon as they finish. A slow fault or a restart
    # therefore holds up only that worker, not the rest of a fixed share.
    outcome = Outcome(pending=list(reversed(job.faults)))
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        runners = [start(replace(job, log=Path(folder, f"{n}.log"))) for n in range(jobs)]
        next_update = time.monotonic() + 30
        try:
            while runners:
                now = time.monotonic()
                if now >= next_update:
                    show_progress(runners, outcome)
                    next_update = now + 30
                ready = set(wait([runner.pipe for runner in runners], timeout=1.0))
                runners = [
                    kept
                    for runner in runners
                    if (kept := follow(runner, outcome, readable=runner.pipe in ready))
                ]
        finally:
            if runners:
                show_progress(runners, outcome)
            for runner in runners:
                runner.process.kill()
                runner.process.join()
                runner.pipe.close()
    return outcome


def show_progress(runners: list[Runner], outcome: Outcome) -> None:
    """Send a bounded snapshot even if no fault has finished."""
    now = time.monotonic()
    active = "; ".join(runner.status(now)[:240] for runner in runners[:6])
    print(
        f"strength: {len(outcome.results)} faults complete, "
        f"{len(outcome.stuck)} replacements; {active}",
        flush=True,
    )


def follow(runner: Runner, outcome: Outcome, *, readable: bool) -> Runner | None:
    """Look after one worker; return it, its replacement, or nothing if it is finished."""
    if readable:
        try:
            listen(runner, outcome)
        except (EOFError, OSError):
            return restart(runner, outcome)
        if runner.done:
            runner.process.join()
            runner.pipe.close()
            return None
    elif runner.running and time.monotonic() - runner.begun > runner.running.seconds:
        return restart(runner, outcome)
    return runner


# --- Judging ----------------------------------------------------------------------------------


def judge_stubs(
    target: faults.Target, fact: worker.Fact, stubbed: list[worker.Result]
) -> tuple[str, str] | None:
    """Tell what is wrong if the tests pass although a function does nothing."""
    name = target.name
    rule, message = "FAULTS", ""
    if not fact.tests:
        message = f"no test reaches `{name}`"
    elif not target.public or fact.exhausted:
        if missed := next((r for r in stubbed if not r.caught), None):
            message = f"no test notices when `{name}` does nothing ({missed.text})"
    elif not fact.property_tests:
        rule, message = (
            "PROPERTY",
            (
                f"no property test reaches `{name}`; "
                "write one with `@given` that states what holds for every input"
            ),
        )
    elif len(fact.inputs) < LEAST_INPUTS:
        rule, message = (
            "PROPERTY",
            (
                f"property tests try too few different inputs on `{name}` "
                f"({len(fact.inputs)}, not {LEAST_INPUTS}); widen the strategies"
            ),
        )
    elif missed := next((r for r in stubbed if not r.by_property), None):
        rule, message = (
            "PROPERTY",
            (
                f"no property test notices when `{name}` does nothing ({missed.text}); "
                "check what it returns or changes"
            ),
        )
    return (rule, message) if message else None


def judge_faults(
    target: faults.Target, tried: list[tuple[faults.Fault, worker.Result]]
) -> str | None:
    """Tell what is wrong if too many small faults went unnoticed."""
    small = [(f, r) for f, r in tried if f.kind is not faults.Kind.STUB]
    missed = [(f, r) for f, r in small if not r.caught]
    silent = any(f.kind is faults.Kind.RAISE for f, _ in missed)
    if not silent and len(missed) <= max(1, MOST_UNNOTICED * len(small)):
        return None
    missed.sort(key=lambda pair: (pair[0].kind is not faults.Kind.RAISE, pair[1].line))
    listed = "".join(f"\n  line {r.line}: {r.text}" for _, r in missed)
    return (
        f"the tests miss {len(missed)} of {len(small)} faults in `{target.name}`. "
        f"Test that behavior, or delete code that changes nothing:{listed}"
    )


def judge(plan: Plan, mine: set[int], outcome: Outcome, promises: errors.Promises) -> list[Finding]:
    """Turn the results into findings about the functions of this shard."""
    found: list[Finding] = []
    number = 0
    for place, ((target, planned), fact) in enumerate(zip(plan, outcome.facts, strict=True)):
        first, number = number, number + len(planned)
        if place not in mine:
            continue
        tried = [(f, outcome.results[first + n]) for n, f in enumerate(planned)]

        def report(rule: str, message: str, where: faults.Target = target) -> None:
            found.append(Finding(where.path, where.line, rule, message))

        for message in promises.broken(target, fact.left) if fact.tests else ():
            report("RAISES", message)
        if fact.tests and any(not result.applied for _, result in tried):
            report("FAULTS", f"`{target.name}` cannot be broken, so its tests cannot be judged")
            continue
        stubbed = [r for f, r in tried if f.kind is faults.Kind.STUB]
        if problem := judge_stubs(target, fact, stubbed):
            report(*problem)
        # If nobody notices that the whole body is gone, its parts are not worth listing.
        if all(r.caught for r in stubbed) and (message := judge_faults(target, tried)):
            report("FAULTS", message)
        if fact.reentered:
            report("RECUR", f"`{target.name}` was called again while it was still running")
    if outcome.spoiled:
        path = outcome.spoiled.partition("::")[0]
        message = (
            f"{outcome.spoiled} fails once faults were tried, though none is left; "
            "keep no state in modules, or reset it before each test"
        )
        found.append(Finding(path, 1, "STATE", message))
    return sorted(found)


def written(root: Path, tests: Iterable[str]) -> set[str]:
    """List every test in some files, without running anything."""
    found: set[str] = set()
    for path in tests:
        tree = ast.parse((root / path).read_text(encoding="utf-8"))
        holders = [tree, *(n for n in tree.body if isinstance(n, ast.ClassDef))]
        found |= {
            f"{path}::{node.name}"
            for holder in holders
            if isinstance(holder, ast.Module) or holder.name.startswith("Test")
            for node in holder.body
            if isinstance(node, faults.FUNCTION) and node.name.startswith("test")
        }
    return found


# --- Running ----------------------------------------------------------------------------------


def read_shard(text: str) -> tuple[int, int]:
    """Read `K/N`, where K lies in 1 to N."""
    place, slash, count = text.partition("/")
    if not (slash and place.isdecimal() and count.isdecimal() and 1 <= int(place) <= int(count)):
        raise argparse.ArgumentTypeError(f"{text} is not K/N with K from 1 to N")
    return int(place), int(count)


def share_of(plan: Plan, place: int, count: int) -> set[int]:
    """Choose the functions of one shard, so that all shards have about as many faults.

    The functions with the most faults go first, each to the shard with the fewest so far. Every
    shard works this out by itself, so the same plan has to give the same answer.
    """
    loads = [0] * count
    mine: set[int] = set()
    for number in sorted(range(len(plan)), key=lambda n: -len(plan[n][1])):
        shard = loads.index(min(loads))
        loads[shard] += len(plan[number][1])
        if shard == place - 1:
            mine.add(number)
    return mine


def note_stuck(root: Path, plan: Plan, stuck: list[int]) -> None:
    """Name the faults that hung or crashed the tests. That counts as noticed, but takes minutes."""
    every = [fault for _, planned in plan for fault in planned]
    for fault in (every[number] for number in sorted(stuck)):
        path = str(root / fault.target.path)
        seeded = faults.seed(Path(path).read_text(encoding="utf-8"), path, fault)
        print(
            f"note: {fault.target.path}:{seeded.line}: a fault in `{fault.target.name}` hung or "
            f"crashed the tests; a quick test that notices it saves minutes: {seeded.text}"
        )


def check(root: Path, given: argparse.Namespace) -> list[Finding]:
    """Check the functions of a repository, print what was tried and return the findings."""
    changed = scope.changed_paths(root, given.since)
    chosen = scope.scope(root, changed)
    chosen.tests[:] = [t for t in chosen.tests if Path(t).name.startswith("test_")]
    plan = faults.plan(root, chosen.sources)
    if not plan:
        if changed is None:
            raise CannotJudgeError("there are no functions to check")
        print("no function is affected by the change")
        return []
    begun = time.monotonic()
    mine = share_of(plan, *given.shard)
    owners = [place for place, (_, planned) in enumerate(plan) for _ in planned]
    numbers = [number for number, place in enumerate(owners) if place in mine]
    print(
        f"strength: {chosen.reason}; {len(chosen.sources)} sources, "
        f"{len(chosen.tests)} test files; preparing {len(numbers)} faults",
        flush=True,
    )
    if chosen.tests:
        job = worker.Job(
            root, chosen.sources, chosen.tests, numbers, Path(), given.patience, watched=mine
        )
        outcome = run(job, max(1, min(given.jobs, len(numbers))))
    else:
        outcome = Outcome(facts=[worker.Fact() for _ in plan])
        outcome.results = {n: worker.Result(n) for n in numbers}
    if missing := sorted(written(root, chosen.tests) - outcome.ran):
        raise CannotJudgeError(f"these tests are written but never run: {', '.join(missing)}")
    unnoticed = sum(not result.caught for result in outcome.results.values())
    place, shards = given.shard
    print(
        f"note: shard {place}/{shards}: {len(mine)} of {len(plan)} functions, "
        f"{len(numbers)} of {len(owners)} faults, {unnoticed} unnoticed, {len(outcome.ran)} tests: "
        f"{time.monotonic() - begun:.1f}s (the tests alone take {outcome.seconds:.1f}s)"
    )
    outcome.report()
    if time.monotonic() - begun > SHARD_TARGET and shards > 1:
        print(
            "note: over 15 minutes; review slow tests and repeated preparation before adding shards"
        )
    note_stuck(root, plan, outcome.stuck)
    return judge(plan, mine, outcome, errors.Promises(root, chosen.sources))


def main(arguments: list[str]) -> int:
    """Print every finding and return the exit code."""
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--since", default="")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--patience", type=float, default=5.0)
    parser.add_argument("--shard", type=read_shard, default=(1, 1))
    given = parser.parse_args(arguments)
    try:
        found = check(Path(given.root).resolve(), given)
    except CannotJudgeError as error:
        print(f"cannot judge the tests: {error}")
        return 2
    print("\n".join([*map(str, found), f"{len(found)} problems"]))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
