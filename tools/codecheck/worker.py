"""Run the tests once as they are, then again for each fault, in one process.

A fault is put into the running program by replacing a function's code, so nothing is imported
again. That makes one fault cost no more than the tests that reach the function. If a fault
makes the program hang, the parent process stops this one and starts another.
"""

from __future__ import annotations

import contextlib
import functools
import gc
import inspect
import os
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from types import CodeType, FunctionType
from typing import TYPE_CHECKING, cast

import hypothesis
import pytest
from _pytest.runner import runtestprotocol

from codecheck import errors, faults

if TYPE_CHECKING:
    from collections.abc import Iterator
    from multiprocessing.connection import Connection

TOOL = 4  # an identifier that coverage, debuggers, profilers and Hypothesis leave free
EXAMPLES = 100
MOST_INPUTS = 10  # Once the property requirement is met, no more examples need spelling out.
MOST_FINITE = 10_000  # enough for real enum/boolean tables, without growing forever
OPTIONS = [
    "-q",
    *("-p", "no:cacheprovider", "-p", "no:randomly", "-p", "no:cov"),
    *("-o", "timeout=0"),
    *("-m", "not hardware"),
    # This process has already imported Hypothesis, which is harmless here.
    *("-W", "ignore::pytest.PytestAssertRewriteWarning"),
]
CACHED = type(functools.cache(len))
SLOWDOWN = 10  # how many times slower a fault may make the tests before it counts as a hang


@dataclass(frozen=True)
class Job:
    """What one process has to do."""

    root: Path
    sources: list[str]
    tests: list[str]
    faults: list[int]
    log: Path
    patience: float  # seconds that a fault may add before it counts as a hang
    watched: set[int] | None = None  # includes functions for which no fault can be made


@dataclass
class Fact:
    """What the tests did with one function before anything was broken."""

    tests: set[int] = field(default_factory=set[int])
    property_tests: set[int] = field(default_factory=set[int])
    inputs: set[str] = field(default_factory=set[str])  # seen in property tests
    all_inputs: set[str] = field(default_factory=set[str])
    possible: int = 0  # how many inputs exist, if they are all enums and booleans
    reentered: bool = False
    left: set[errors.Lineage] = field(default_factory=set[errors.Lineage])  # errors that came out

    @property
    def exhausted(self) -> bool:
        """Whether the tests tried every possible input."""
        return bool(self.tests) and len(self.all_inputs) >= self.possible


@dataclass(frozen=True)
class Baseline:
    """The tests passed; this is what they did."""

    facts: list[Fact]
    ran: set[str]
    seconds: float
    durations: dict[str, float] = field(default_factory=dict[str, float])


@dataclass(frozen=True)
class Testing:
    """The current test outside a fault, including the clean run."""

    name: str


@dataclass(frozen=True)
class Broken:
    """A test failed although nothing was broken on purpose."""

    test: str
    why: str


@dataclass(frozen=True)
class Begun:
    """A fault is being tried, and should take no longer than this."""

    number: int
    seconds: float
    function: str = ""


@dataclass(frozen=True)
class Result:
    """Whether a fault was noticed."""

    number: int
    line: int = 0
    text: str = ""
    caught: bool = False
    by_property: bool = False
    applied: bool = True
    durations: dict[str, float] = field(default_factory=dict[str, float])


@dataclass(frozen=True)
class Done:
    """Every fault was tried. `spoiled` is a test that fails now, without any fault."""

    spoiled: str


type Message = Testing | Baseline | Broken | Begun | Result | Done


def describe(value: object) -> str:
    """Spell out an argument, so that different values differ and equal ones do not."""
    with contextlib.suppress(Exception):
        if type(value).__repr__ is object.__repr__ and hasattr(value, "__dict__"):
            return f"{type(value).__qualname__}{vars(value)!r}"
        return repr(value)
    return f"{type(value).__qualname__} that cannot be shown"


def variety(value: object) -> int:
    """Count the values an argument can take; anything but an enum or a boolean is endless."""
    if value is None:
        return 1
    if isinstance(value, Enum):
        return len(type(value))
    return 2 if isinstance(value, bool) else sys.maxsize


def possible_inputs(arguments: list[object]) -> int:
    """Count combinations of enum and boolean arguments, or return `sys.maxsize` if open-ended."""
    possible = 1
    for argument in arguments:
        count = variety(argument)
        if count >= sys.maxsize or possible >= sys.maxsize // max(1, count):
            return sys.maxsize
        possible *= count
    return possible


class Watcher:
    """Notes which functions the tests reach, and with which inputs."""

    def __init__(
        self, root: Path, targets: list[faults.Target], watched: set[int] | None = None
    ) -> None:
        """Prepare to watch some functions."""
        self.facts = [Fact() for _ in targets]
        self.places = {str(root / target.path): list[int]() for target in targets}
        self.public = {number for number, target in enumerate(targets) if target.public}
        for number, target in enumerate(targets):
            self.places[str(root / target.path)].append(number)
        self.watched = watched
        self.targets = targets
        self.owners: dict[int, tuple[CodeType, int | None]] = {}
        self.test = 0
        self.in_property = False
        self.busy = False
        self.thrown: BaseException | None = None

    def owner(self, code: CodeType) -> int | None:
        """Find the function that some code belongs to; code inside it counts too."""
        # Code from different files compares equal if its text does, so go by identity. Keeping
        # the code alive stops its identity from being used again.
        if id(code) not in self.owners:
            found = None
            for number in self.places.get(str(Path(code.co_filename)), ()):
                if self.targets[number].line <= code.co_firstlineno <= self.targets[number].end:
                    found = number
            if self.watched is not None and found not in self.watched:
                found = None
            self.owners[id(code)] = (code, found)
        return self.owners[id(code)][1]

    def entered(self, code: CodeType, _offset: int) -> object:
        """Note that a function was called."""
        number = self.owner(code)
        if number is None:
            return sys.monitoring.DISABLE
        frame = inspect.currentframe()
        frame = frame.f_back if frame else None
        if self.busy or frame is None:
            return None
        self.busy = True
        fact, target = self.facts[number], self.targets[number]
        fact.tests.add(self.test)
        if self.in_property:
            fact.property_tests.add(self.test)
        if number in self.public and (code.co_qualname, code.co_firstlineno) == (
            target.name,
            target.line,
        ):
            self.note_inputs(fact, code, frame.f_locals)
        free = [id(frame.f_locals.get(name)) for name in code.co_freevars]
        outer = frame.f_back
        while outer and not fact.reentered:
            fact.reentered = outer.f_code is code and free == [
                id(outer.f_locals.get(name)) for name in code.co_freevars
            ]
            outer = outer.f_back
        self.busy = False
        return None

    def threw(self, code: CodeType, _offset: int, error: BaseException) -> None:
        """Remember an error from a `with` block, which a context manager only passes back."""
        if self.owner(code) is not None:
            self.thrown = error

    def left(self, code: CodeType, _offset: int, error: BaseException) -> None:
        """Note that an error came out of a function."""
        number = None if self.busy else self.owner(code)
        if number is None or error is self.thrown:
            return
        target = self.targets[number]
        if (code.co_qualname, code.co_firstlineno) == (target.name, target.line):
            self.facts[number].left |= {errors.lineage(error)} - {()}

    def note_inputs(self, fact: Fact, code: CodeType, values: object) -> None:
        """Remember the arguments of a call, bounding property and finite-domain sets apart."""
        need_property = self.in_property and len(fact.inputs) < MOST_INPUTS
        need_finite = fact.possible < sys.maxsize
        if not need_property and not need_finite:
            return
        starred = bool(code.co_flags & inspect.CO_VARARGS) + bool(
            code.co_flags & inspect.CO_VARKEYWORDS
        )
        count = code.co_argcount + code.co_kwonlyargcount + starred
        local = cast("dict[str, object]", values)
        arguments = [local.get(name) for name in code.co_varnames[:count]]
        if need_finite:
            fact.possible = max(fact.possible, possible_inputs(arguments))
            if fact.possible >= sys.maxsize:
                fact.all_inputs.clear()
                need_finite = False
        need_all = need_finite and len(fact.all_inputs) < min(fact.possible, MOST_FINITE)
        if not need_property and not need_all:
            return
        text = ", ".join(describe(argument) for argument in arguments)
        if need_all:
            fact.all_inputs.add(text)
        if need_property:
            fact.inputs.add(text)


class Plugin:
    """Takes over pytest's loop over the tests."""

    def __init__(self, job: Job, parent: Connection) -> None:
        """Remember what to do, and where to send what happens."""
        plan = faults.plan(job.root, job.sources)
        self.root = job.root
        self.patience = job.patience
        self.caches: list[functools._lru_cache_wrapper[object]] = []
        self.targets = [target for target, _ in plan]
        self.every = [(n, fault) for n, (_, found) in enumerate(plan) for fault in found]
        self.watched = job.watched
        self.parent = parent
        self.why = ""
        self.collected: set[str] = set()
        self.seconds: list[float] = []

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection(self) -> None:
        """Make Hypothesis repeatable before any test file is read."""
        hypothesis.settings.register_profile(
            "strength",
            database=None,
            derandomize=True,
            deadline=None,
            max_examples=EXAMPLES,
            report_multiple_bugs=False,
            phases=(hypothesis.Phase.explicit, hypothesis.Phase.generate),
            suppress_health_check=list(hypothesis.HealthCheck),
        )
        hypothesis.settings.load_profile("strength")

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
        """Note every test that was found, before any is left out."""
        self.collected = {
            f"{item.path.relative_to(self.root).as_posix()}::"
            f"{getattr(item, 'originalname', None) or item.name}"
            for item in items
        }

    def passes(self, item: pytest.Item) -> bool:
        """Run one test, starting with empty caches."""
        for cached in self.caches:
            cached.cache_clear()
        reports = runtestprotocol(item, log=False, nextitem=None)
        failed = [report for report in reports if report.failed]
        self.why = str(failed[0].longrepr) if failed else ""
        return not failed

    def pytest_runtestloop(self, session: pytest.Session) -> bool:
        """Run the tests as they are, then once for each fault."""
        items = session.items
        files = {str(self.root / target.path) for target in self.targets}
        self.caches = [
            found
            for found in gc.get_objects()
            if isinstance(found, CACHED)
            and getattr(inspect.unwrap(found), "__code__", None)
            and str(Path(inspect.unwrap(found).__code__.co_filename)) in files
        ]
        watcher = Watcher(self.root, self.targets, self.watched)
        if not self.baseline(items, watcher):
            return True
        live: defaultdict[faults.Place, list[FunctionType]] = defaultdict(list)
        for found in gc.get_objects():
            if isinstance(found, FunctionType):
                code = found.__code__
                if (path := str(Path(code.co_filename))) in files:
                    live[path, code.co_qualname, code.co_firstlineno].append(found)
        for number in iter(self.parent.recv, None):
            owner, fault = self.every[number]
            self.parent.send(self.attempt(number, fault, watcher.facts[owner], live, items))
        spoiled = ""
        for item in items:
            self.parent.send(Testing(item.nodeid))
            if not self.passes(item):
                spoiled = item.nodeid
                break
        self.parent.send(Done(spoiled))
        return True

    def baseline(self, items: list[pytest.Item], watcher: Watcher) -> bool:
        """Watch every test run once; tell whether they all passed."""
        monitoring, events = sys.monitoring, sys.monitoring.events
        monitoring.use_tool_id(TOOL, "strength")
        monitoring.register_callback(TOOL, events.PY_START, watcher.entered)
        monitoring.register_callback(TOOL, events.PY_THROW, watcher.threw)
        monitoring.register_callback(TOOL, events.PY_UNWIND, watcher.left)
        for number, item in enumerate(items):
            self.parent.send(Testing(item.nodeid))
            watcher.test = number
            test = getattr(item, "obj", None)
            watcher.in_property = bool(getattr(test, "is_hypothesis_test", False))
            monitoring.set_events(TOOL, events.PY_START | events.PY_THROW | events.PY_UNWIND)
            begun = time.perf_counter()
            passed = self.passes(item)
            self.seconds.append(time.perf_counter() - begun)
            monitoring.set_events(TOOL, 0)
            if not passed:
                self.parent.send(Broken(item.nodeid, self.why))
                return False
        monitoring.free_tool_id(TOOL)
        self.parent.send(
            Baseline(
                watcher.facts,
                self.collected,
                sum(self.seconds),
                {item.nodeid: self.seconds[i] for i, item in enumerate(items)},
            )
        )
        return True

    def attempt(
        self,
        number: int,
        fault: faults.Fault,
        fact: Fact,
        live: dict[faults.Place, list[FunctionType]],
        items: list[pytest.Item],
    ) -> Result:
        """Put in one fault, run the tests that reach it until one fails, and take it out."""
        path = str(self.root / fault.target.path)
        source = Path(path).read_text(encoding="utf-8")
        seeded = faults.seed(source, path, fault)
        found = live.get((path, fault.target.name, fault.target.line), [])
        properties = fact.property_tests
        # A stub has to be noticed by a property test, so those go first. Otherwise the
        # quickest test goes first.
        first = properties if fault.kind is faults.Kind.STUB else set[int]()
        tests = sorted(fact.tests, key=lambda n: (n not in first, self.seconds[n]))
        limit = self.patience + SLOWDOWN * sum(self.seconds[n] for n in tests)
        self.parent.send(Begun(number, limit, f"{fault.target.path}:{fault.target.name}"))
        with_fault = Exchange(found, fault, seeded)
        caught = None
        durations: dict[str, float] = {}
        if with_fault.put_in():
            for n in tests:
                begun = time.perf_counter()
                passed = self.passes(items[n])
                durations[items[n].nodeid] = time.perf_counter() - begun
                if not passed:
                    caught = n
                    break
        with_fault.take_out()
        return Result(
            number,
            seeded.line,
            seeded.text,
            caught=caught is not None,
            by_property=caught in properties,
            applied=with_fault.applied,
            durations=durations,
        )


class Exchange:
    """Puts a fault into every live copy of a function, and takes it out again."""

    def __init__(
        self, live: list[FunctionType], fault: faults.Fault, seeded: faults.Seeded
    ) -> None:
        """Remember how the functions are now."""
        self.before = [(f, f.__code__, f.__defaults__, f.__kwdefaults__) for f in live]
        self.fault = fault
        self.seeded = seeded
        self.applied = False

    def put_in(self) -> bool:
        """Put the fault in; tell whether that was possible."""
        for function, code, positional, named in self.before:
            if self.fault.kind is faults.Kind.DEFAULT:
                values = list(positional or ())
                if self.fault.place < len(values):
                    values[self.fault.place] = self.seeded.default
                    function.__defaults__ = tuple(values)
                else:
                    names = code.co_varnames[code.co_argcount :][: code.co_kwonlyargcount]
                    name = names[self.fault.place - len(values)]
                    function.__kwdefaults__ = {**(named or {}), name: self.seeded.default}
                self.applied = True
            for new in same_function(self.seeded.module, code):
                function.__code__ = new
                self.applied = True
        return self.applied

    def take_out(self) -> None:
        """Restore every function."""
        for function, code, positional, named in self.before:
            function.__code__ = code
            function.__defaults__ = positional
            function.__kwdefaults__ = named


def same_function(module: CodeType | None, old: CodeType) -> Iterator[CodeType]:
    """Find a function in a compiled module, if it can take the place of the old one."""
    pending = [module] if module else []
    while pending:
        code = pending.pop()
        pending += [inner for inner in code.co_consts if isinstance(inner, CodeType)]
        if (code.co_qualname, code.co_firstlineno, code.co_freevars) == (
            old.co_qualname,
            old.co_firstlineno,
            old.co_freevars,
        ):
            yield code


def work(job: Job, parent: Connection) -> None:
    """Try some faults and send back what happened. Runs in a process of its own."""
    with job.log.open("w") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    # The tests' files go where the parent cleans up, also if this process is killed.
    tempfile.tempdir = os.environ["TMPDIR"] = tempfile.mkdtemp(dir=job.log.parent)
    # Set before NumPy is imported. Otherwise, each process starts a thread for every processor,
    # and they keep each other waiting.
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.chdir(job.root)
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(path) for path in sorted(job.root.glob("packages/*/src"))]
    plugin = Plugin(job, parent)
    pytest.main([*OPTIONS, *job.tests], plugins=[plugin])
    parent.close()
