"""Prove that critical functions do what the owner approved, for every input.

    python tools/codecheck/proof.py [ROOT]
        --jobs N            How many processes to use.
        --patience SECONDS  How much computing time one claim may take.

A proof is a function in tests/acceptance/proofs/ whose name starts with `prove_`. Its parameters
are the inputs, and it fails if any value of their types makes it raise an error:

    def prove_the_rate_stays_in_range(rate: RadiansPerSecond) -> None:
        limited = limit_rate(rate)
        assert -LIMIT <= limited <= LIMIT
        assert limited == rate or not -LIMIT <= rate <= LIMIT

To leave inputs out, return early: `if step < 0: return`. For code that acts on hardware or files,
pass a stand-in that records the calls. Decimal numbers include `nan` and infinity. Claims that
compare three or more of them can run out of time; whole numbers take a fraction of it.

PROOF  Each proof holds for every input. A proof that cannot be finished in time fails too.
IDLE   Some proof fails if a function that it names does nothing. Otherwise the proof shows
       little, so it must also say what the function has to do, not only what it must avoid.
POWER  A function that uses something on the list `powerful` in pyproject.toml, such as moving
       the gimbal, is named in a proof.

A proof covers one call, starting from freshly loaded modules. It says nothing about what earlier
calls left behind in a module. The exit code is 0 when nothing was found, 1 when something was,
and 2 when there was nothing to check.
"""

from __future__ import annotations

import argparse
import ast
import multiprocessing
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import TYPE_CHECKING, cast

# `python -P` leaves out this file's own directory, so that nothing there can hide a library.
sys.path.append(str(Path(__file__).resolve().parents[1]))

from codecheck import faults, prover, rules, scope, specs
from codecheck.prover import Answer, Task, Verdict
from codecheck.rules import Finding

if TYPE_CHECKING:
    from collections.abc import Iterator

PROOFS = "tests/acceptance/proofs"

type Plan = dict[faults.Place, tuple[faults.Target, list[faults.Fault]]]


# --- Proofs -----------------------------------------------------------------------------------


def claims(root: Path) -> Iterator[tuple[str, int, str]]:
    """List every claim with its file and line; a file without any is listed with no name."""
    for path in sorted((root / PROOFS).rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name.startswith(prover.PREFIX)
        ]
        where = path.relative_to(root).as_posix()
        if not found:
            yield where, 1, ""
        for node in found:
            yield where, faults.first_line(node), node.name


def judge(task: Task, verdict: Verdict) -> Finding | None:
    """Say what is wrong with one claim, if anything is."""
    match verdict.answer:
        case Answer.PROVEN:
            return None
        case Answer.FALSE:
            message = f"`{task.name}` does not hold: {verdict.text}. Fix the code, not the proof"
        case Answer.UNKNOWN:
            message = (
                f"`{task.name}` was not proven within {task.patience:.0f} s, although no input "
                "was found that breaks it. Make the code simpler: fewer branches, and no loop "
                "whose length depends on an input"
            )
        case Answer.BROKEN:
            message = f"`{task.name}` cannot be tried: {verdict.text}"
    return Finding(task.path, verdict.line, "PROOF", message)


def idle(
    plan: Plan, proven: dict[Task, Verdict], results: dict[Task, Verdict]
) -> Iterator[Finding]:
    """Report functions that could do nothing without any proof failing."""
    missed: dict[faults.Fault, tuple[Task, str]] = {}
    noticed: set[faults.Fault] = set()
    for task, verdict in results.items():
        if task.fault is None:
            continue
        if verdict.answer is Answer.FALSE:
            noticed.add(task.fault)
        else:
            missed.setdefault(task.fault, (task, verdict.text))
    lines = {(task.path, task.name): verdict.line for task, verdict in proven.items()}
    reported: set[faults.Target] = set()
    for fault, (task, text) in missed.items():
        if fault in noticed or fault.target in reported:
            continue
        reported.add(fault.target)
        yield Finding(
            task.path,
            lines[task.path, task.name],
            "IDLE",
            f"no proof fails when `{fault.target.name}` does nothing ({text}); "
            "also state what it has to do",
        )
    known = set(plan)
    for task, verdict in proven.items():
        if not verdict.named & known:
            message = f"`{task.name}` names no function in packages/, so it proves nothing"
            yield Finding(task.path, verdict.line, "IDLE", message)


def try_broken(
    pool: ProcessPoolExecutor,
    root: Path,
    plan: Plan,
    proven: dict[Task, Verdict],
    patience: float,
) -> dict[Task, Verdict]:
    """Try each distinct stub fault on fastest proven claims first, stopping once one catches it."""
    pending: dict[faults.Fault, list[Task]] = {}
    ordered = sorted(proven.items(), key=lambda pair: (pair[1].seconds, pair[0].path, pair[0].name))
    for task, verdict in ordered:
        for place in sorted(verdict.named & set(plan)):
            for fault in plan[place][1]:
                if fault.kind is faults.Kind.STUB:
                    candidate = Task(root, task.path, task.name, patience, fault)
                    pending.setdefault(fault, []).append(candidate)
    results: dict[Task, Verdict] = {}
    while pending:
        wave = [queue.pop(0) for queue in pending.values()]
        pending = {fault: queue for fault, queue in pending.items() if queue}
        for task, verdict in zip(wave, pool.map(prover.work, wave), strict=True):
            results[task] = verdict
            if verdict.answer is Answer.FALSE and task.fault is not None:
                pending.pop(task.fault, None)
    return results


def prove_all(
    root: Path, plan: Plan, jobs: int, patience: float
) -> tuple[list[Finding], set[faults.Place]]:
    """Try every claim; return what is wrong, and which functions the claims name."""
    found: list[Finding] = []
    tasks: list[Task] = []
    for path, line, name in claims(root):
        if name:
            tasks.append(Task(root, path, name, patience))
        else:
            message = f"no function here starts with `{prover.PREFIX}`"
            found.append(Finding(path, line, "PROOF", message))
    if not tasks:
        return found, set()
    # Each claim gets a process of its own. Where processes can be copied, the solver is loaded
    # once and every copy starts with it.
    copies = "forkserver" in multiprocessing.get_all_start_methods()
    method = "forkserver" if copies else "spawn"
    context = multiprocessing.get_context(method)
    if copies:
        context.set_forkserver_preload(["codecheck.prover"])
    with ProcessPoolExecutor(jobs, context, max_tasks_per_child=1) as pool:
        first = dict(zip(tasks, pool.map(prover.work, tasks), strict=True))
        found += filter(None, (judge(task, verdict) for task, verdict in first.items()))
        proven = {task: v for task, v in first.items() if v.answer is Answer.PROVEN}
        results = try_broken(pool, root, plan, proven, patience)
    found += idle(plan, proven, results)
    print(f"{len(proven)} of {len(tasks)} claims proven; {len(results)} tried on broken code")
    return found, {place for verdict in first.values() for place in verdict.named}


# --- Powerful calls ---------------------------------------------------------------------------


def powerful(root: Path) -> list[str]:
    """Read the list of powerful calls."""
    path = root / "pyproject.toml"
    if not path.exists():
        return []
    tools = tomllib.loads(path.read_text(encoding="utf-8")).get("tool", {})
    return cast("list[str]", tools.get("codecheck", {}).get("powerful", []))


def first_name(node: ast.expr) -> str:
    """Give the `a` of `a.b.c`, or nothing if the expression starts with something else."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else ""


def uses(module: rules.Module, call: str, *, is_method: bool) -> set[int]:
    """List the lines of a module that mention a powerful call, whether or not they call it.

    What an object is cannot be read from the text, so any method with the same name counts.
    """
    home, _, last = call.rpartition(".")
    names = {a for a, full in module.imports.items() if full.rpartition(".")[2] == last}
    if module.name == home:
        names.add(last)
    return {
        node.lineno
        for node in ast.walk(module.tree)
        if (isinstance(node, ast.Name) and not is_method and node.id in names)
        or (
            isinstance(node, ast.Attribute)
            and node.attr == last
            and (is_method or first_name(node) in module.imports)
        )
    }


def unproven(
    modules: list[rules.Module], calls: list[str], named: set[faults.Place]
) -> Iterator[Finding]:
    """Report code that uses a powerful call although no proof names it."""
    known = {
        f"{module.name}.{item.name}": isinstance(item.owner, ast.ClassDef)
        for module in modules
        for item in specs.items(module.tree)
    }
    for call in calls:
        if call not in known:
            message = f"`{call}`, on the list of powerful calls, is not in packages/"
            yield Finding("pyproject.toml", 1, "POWER", message)
            continue
        for module in modules:
            spans = [
                (faults.first_line(node), node.end_lineno or node.lineno, name)
                for name, node in faults.functions(module.tree)
            ]
            for line in sorted(uses(module, call, is_method=known[call])):
                owner = next((s for s in spans if s[0] <= line <= s[1]), None)
                if owner is None:
                    message = f"`{call}` may only be used inside a function, which needs a proof"
                elif (module.path, owner[2], owner[0]) in named:
                    continue
                else:
                    message = (
                        f"`{owner[2]}` uses `{call}`, so it needs an approved proof in {PROOFS}/. "
                        "Ask the owner, or leave this call to a function that has one"
                    )
                yield Finding(module.path, line, "POWER", message)


# --- Running ----------------------------------------------------------------------------------


def main(arguments: list[str]) -> int:
    """Print every finding and return the exit code."""
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--patience", type=float, default=60.0)
    given = parser.parse_args(arguments)
    root = Path(given.root).resolve()
    modules = [rules.load(root, path) for path in sorted(root.glob(scope.SOURCES))]
    if not modules:
        print("nothing to check")
        return 2
    plan: Plan = {
        (target.path, target.name, target.line): (target, found)
        for target, found in faults.plan(root, [module.path for module in modules])
    }
    try:
        found, named = prove_all(root, plan, given.jobs, given.patience)
    except BrokenProcessPool:
        print("cannot judge the proofs: one of them hangs, or ends the program")
        return 1
    found += unproven(modules, powerful(root), named)
    print("\n".join([*map(str, sorted(found)), f"{len(found)} problems"]))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
