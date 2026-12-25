"""Find functions whose tests would not notice if they were wrong.

    python tools/codecheck/strength.py [ROOT]
        --since COMMIT    Only what changed since then, and what imports that.
        --jobs N          How many processes to use.
        --patience SECONDS
                          How long a fault may hold up the tests before it counts as a hang.
        --verbose         Also list every fault that went unnoticed.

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

If the variable FACTORY_CHANGED names a file with a JSON list of changed paths, only those are
checked, as with `--since`. The exit code is 0 when nothing was found, 1 when something was, and
2 when the check could not be done.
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
from typing import TYPE_CHECKING, cast

# `python -P` leaves out this file's own directory, so that nothing there can hide a library.
sys.path.append(str(Path(__file__).resolve().parents[1]))

import ast

from codecheck import errors, faults, scope, worker
from codecheck.rules import Finding

if TYPE_CHECKING:
    from collections.abc import Iterable
    from multiprocessing.connection import Connection
    from multiprocessing.context import SpawnProcess

LEAST_INPUTS = 10
MOST_UNNOTICED = 0.2
SHOWN = 4
LOG_TAIL = 1500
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


@dataclass
class Outcome:
    """What all workers found."""

    facts: list[worker.Fact] = field(default_factory=list[worker.Fact])
    ran: set[str] = field(default_factory=set[str])
    seconds: float = 0.0
    results: dict[int, worker.Result] = field(default_factory=dict[int, worker.Result])
    spoiled: str = ""


# --- Running the workers ----------------------------------------------------------------------


def start(job: worker.Job) -> Runner:
    """Start one worker."""
    ours, theirs = SPAWN.Pipe(duplex=False)
    process = SPAWN.Process(target=worker.work, args=(job, theirs), daemon=True)
    process.start()
    theirs.close()
    return Runner(job, process, cast("Connection", ours))


def listen(runner: Runner, outcome: Outcome) -> None:
    """Take in one message of a worker."""
    message: worker.Message = runner.pipe.recv()
    match message:
        case worker.Broken():
            raise CannotJudgeError(f"{message.test} fails before anything is broken\n{message.why}")
        case worker.Baseline():
            outcome.facts, outcome.ran = message.facts, message.ran
            outcome.seconds = message.seconds
        case worker.Begun():
            runner.running, runner.begun = message, time.monotonic()
        case worker.Result():
            runner.running = None
            outcome.results[message.number] = message
        case worker.Done():
            runner.done = True
            outcome.spoiled = outcome.spoiled or message.spoiled


def restart(runner: Runner, outcome: Outcome) -> Runner:
    """Replace a worker that hangs or died on a fault, which counts as noticing the fault."""
    runner.process.kill()
    runner.process.join()
    if runner.running is None:
        log = runner.job.log.read_text(encoding="utf-8", errors="replace")
        reason = "the tests ended early, as if one of them stops the program"
        raise CannotJudgeError(f"{reason}\n{log[-LOG_TAIL:]}")
    number = runner.running.number
    text = "made the tests hang or crash"
    outcome.results[number] = worker.Result(number, text=text, caught=True, by_property=True)
    left = [n for n in runner.job.faults if n not in outcome.results]
    job = runner.job
    return start(replace(job, faults=left))


def run(job: worker.Job, jobs: int) -> Outcome:
    """Try every fault of a job, shared out over some processes."""
    outcome = Outcome()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        runners = [
            start(replace(job, faults=job.faults[n::jobs], log=Path(folder, f"{n}.log")))
            for n in range(jobs)
        ]
        try:
            while runners:
                ready = set(wait([runner.pipe for runner in runners], timeout=1.0))
                runners = [
                    kept
                    for runner in runners
                    if (kept := follow(runner, outcome, readable=runner.pipe in ready))
                ]
        finally:
            for runner in runners:
                runner.process.kill()
                runner.process.join()
    return outcome


def follow(runner: Runner, outcome: Outcome, *, readable: bool) -> Runner | None:
    """Look after one worker; return it, its replacement, or nothing if it is finished."""
    if readable:
        try:
            listen(runner, outcome)
        except (EOFError, OSError):
            return restart(runner, outcome)
        if runner.done:
            runner.process.join()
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
    examples = "; ".join(f"line {r.line}: {r.text}" for _, r in missed[:SHOWN])
    return (
        f"the tests miss {len(missed)} of {len(small)} faults in `{target.name}` ({examples}). "
        "Test that behavior, or delete code that changes nothing"
    )


def judge(plan: Plan, outcome: Outcome, promises: errors.Promises) -> list[Finding]:
    """Turn the results into findings."""
    found: list[Finding] = []
    number = 0
    for (target, planned), fact in zip(plan, outcome.facts, strict=True):
        tried = [(f, outcome.results[number + n]) for n, f in enumerate(planned)]
        number += len(planned)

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


def check(root: Path, given: argparse.Namespace) -> list[Finding]:
    """Check the functions of a repository, print what was tried and return the findings."""
    changed = scope.changed_paths(root, given.since)
    chosen = scope.scope(root, changed)
    chosen.tests[:] = [t for t in chosen.tests if Path(t).name.startswith("test_")]
    plan = faults.plan(root, chosen.sources)
    count = sum(len(planned) for _, planned in plan)
    if not plan:
        if changed is None:
            raise CannotJudgeError("there are no functions to check")
        print("no function is affected by the change")
        return []
    begun = time.monotonic()
    if chosen.tests:
        numbers = list(range(count))
        job = worker.Job(root, chosen.sources, chosen.tests, numbers, Path(), given.patience)
        outcome = run(job, max(1, min(given.jobs, count)))
    else:
        outcome = Outcome([worker.Fact() for _ in plan])
        outcome.results = {n: worker.Result(n) for n in range(count)}
    if missing := sorted(written(root, chosen.tests) - outcome.ran):
        raise CannotJudgeError(f"these tests are written but never run: {', '.join(missing)}")
    if given.verbose:
        list_unnoticed(plan, outcome)
    print(
        f"{len(plan)} functions, {count} faults, {len(outcome.ran)} tests: "
        f"{time.monotonic() - begun:.1f}s (the tests alone take {outcome.seconds:.1f}s)"
    )
    return judge(plan, outcome, errors.Promises(root, chosen.sources))


def list_unnoticed(plan: Plan, outcome: Outcome) -> None:
    """Print every fault that no test noticed."""
    every = [fault for _, planned in plan for fault in planned]
    by_target: defaultdict[str, list[str]] = defaultdict(list)
    for number, fault in enumerate(every):
        result = outcome.results[number]
        if not result.caught:
            where = f"{fault.target.path}:{result.line}"
            by_target[fault.target.name].append(f"  {where}: {result.text}")
    for name, lines in by_target.items():
        print("\n".join([f"unnoticed in `{name}`:", *lines]))


def main(arguments: list[str]) -> int:
    """Print every finding and return the exit code."""
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--since", default="")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--patience", type=float, default=5.0)
    parser.add_argument("--verbose", action="store_true")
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
