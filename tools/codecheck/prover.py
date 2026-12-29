"""Try to prove one claim in a process of its own.

If every input is an enum or a boolean, every combination is tried. Otherwise CrossHair follows
each path through the code with symbols instead of values, and asks a solver whether any value
can make the claim fail. It finishes only if that covers every value the types allow.
"""

import ast
import faulthandler
import importlib.util
import inspect
import itertools
import os
import sys
import time
import traceback
import typing
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from pathlib import Path
from types import FunctionType, ModuleType
from typing import TYPE_CHECKING, cast

from crosshair.auditwall import SideEffectDetected, engage_auditwall
from crosshair.condition_parser import POSTCONDITION, ConditionExpr, Conditions
from crosshair.core import ConditionCheckable
from crosshair.core_and_libs import MessageType, run_checkables
from crosshair.fnutil import FunctionInfo
from crosshair.options import DEFAULT_OPTIONS, AnalysisOptionSet

from codecheck import faults, worker

if TYPE_CHECKING:
    from crosshair.statespace import AnalysisMessage

PREFIX = "prove_"
MOST_COMBINATIONS = 100_000
HANG = 3  # how many times its computing time a claim may take before its process is ended


class Answer(Enum):
    """What came of trying to prove a claim."""

    PROVEN = auto()  # it holds for every input
    FALSE = auto()  # some input breaks it
    UNKNOWN = auto()  # nothing breaks it, but not every input was covered
    BROKEN = auto()  # it could not be tried


@dataclass(frozen=True)
class Task:
    """One claim to try, with a fault in the code if one is given."""

    root: Path
    path: str
    name: str
    patience: float
    fault: faults.Fault | None = None


@dataclass(frozen=True)
class Verdict:
    """What came of one task."""

    answer: Answer
    line: int = 1
    text: str = ""
    named: frozenset[faults.Place] = field(
        default_factory=frozenset[faults.Place]
    )  # what the claim is about
    seconds: float = 0.0


# --- What a claim is about --------------------------------------------------------------------


def words(tree: ast.Module, name: str) -> set[str]:
    """List every name that a claim uses, itself or through other parts of its file."""
    return {
        node.id if isinstance(node, ast.Name) else node.attr
        for statement in tree.body
        if not (
            isinstance(statement, faults.FUNCTION)
            and statement.name.startswith(PREFIX)
            and statement.name != name
        )
        for node in ast.walk(statement)
        if isinstance(node, ast.Name | ast.Attribute)
    }


def plain(value: object) -> FunctionType | None:
    """Find the function behind a method, a property or a decorator."""
    value = cast("object", getattr(value, "__func__", value))
    if isinstance(value, property):
        value = value.fget
    if callable(value):
        value = cast("object", inspect.unwrap(value))
    return value if isinstance(value, FunctionType) else None


def functions(module: ModuleType, used: set[str], root: Path) -> dict[faults.Place, FunctionType]:
    """Find the functions in packages/ that some names of a module stand for."""
    held = [value for name, value in vars(module).items() if name in used]
    for value in tuple(held):
        if isinstance(value, ModuleType):
            held += [inner for name, inner in vars(value).items() if name in used]
    for value in tuple(held):
        if isinstance(value, type):
            held += [
                inner
                for kind in value.__mro__
                for name, inner in vars(kind).items()
                if name in used
            ]
    found: dict[faults.Place, FunctionType] = {}
    for function in filter(None, map(plain, held)):
        code = function.__code__
        path = Path(code.co_filename)
        if path.is_relative_to(root / "packages"):
            place = (path.relative_to(root).as_posix(), code.co_qualname, code.co_firstlineno)
            found[place] = function
    return found


def break_function(found: dict[faults.Place, FunctionType], root: Path, fault: faults.Fault) -> str:
    """Put a fault into a function, and say what it changed."""
    target = fault.target
    path = root / target.path
    function = found[target.path, target.name, target.line]
    seeded = faults.seed(path.read_text(encoding="utf-8"), str(path), fault)
    function.__code__ = next(worker.same_function(seeded.module, function.__code__))
    return seeded.text


# --- Two ways to prove a claim ----------------------------------------------------------------


def choices(kind: object) -> list[object] | None:
    """List every value of a type, if it is an enum or a boolean."""
    if kind is bool:
        return [False, True]
    if isinstance(kind, type) and issubclass(kind, Enum):
        return list(kind)
    return None


def spelled(error: BaseException) -> str:
    """Name an error with its message."""
    if isinstance(error, SideEffectDetected):
        return "the code reaches outside the program; hand it a stand-in that records calls"
    return f"{type(error).__name__}: {error}".removesuffix(": ")


def try_all(claim: FunctionType, values: list[list[object]]) -> Verdict:
    """Try every combination of inputs."""
    for given in itertools.product(*values):
        try:
            claim(*given)
        except Exception as error:  # noqa: BLE001 - whatever it is, the claim does not hold
            trace = traceback.extract_tb(error.__traceback__)
            own = [f.lineno for f in trace if f.filename == claim.__code__.co_filename]
            shown = ", ".join(str(value) for value in given)
            text = f"{claim.__name__}({shown}) gives {spelled(error)}"
            return Verdict(Answer.FALSE, own[0] or 1, text)
    return Verdict(Answer.PROVEN)


def solve(claim: FunctionType, patience: float) -> Verdict:
    """Let CrossHair look for an input that breaks the claim, on every path."""
    info = FunctionInfo.from_fn(claim)
    resolved = info.get_callable()
    if resolved is None:
        return Verdict(Answer.BROKEN, text="cannot be read by CrossHair")
    # Without a condition of its own, the claim fails exactly if it raises an error. CrossHair's
    # usual way to read `assert` would take the first ones for assumptions.
    code = claim.__code__
    passes = ConditionExpr(POSTCONDITION, lambda _: True, code.co_filename, code.co_firstlineno, "")
    conditions = Conditions(
        claim,
        claim,
        [],
        [passes],
        raises=frozenset(),
        sig=resolved[1],
        mutable_args=None,
        fn_syntax_messages=[],
    )
    options = DEFAULT_OPTIONS.overlay(
        AnalysisOptionSet(
            per_condition_timeout=patience,
            per_path_timeout=patience,
            max_uninteresting_iterations=sys.maxsize,
            report_all=True,
        )
    )
    messages: list[AnalysisMessage] = run_checkables(
        [ConditionCheckable(info, options, conditions)]
    )
    states = {message.state for message in messages}
    if states == {MessageType.CONFIRMED}:
        return Verdict(Answer.PROVEN)
    if not messages or states <= {MessageType.CONFIRMED, MessageType.CANNOT_CONFIRM}:
        return Verdict(Answer.UNKNOWN)
    worst = next(m for m in messages if m.state is not MessageType.CONFIRMED)
    text = " ".join(worst.message.split())
    if SideEffectDetected.__name__ in text:
        text = spelled(SideEffectDetected())
    return Verdict(Answer.FALSE, worst.line, text)


# --- Running ----------------------------------------------------------------------------------


def load(path: Path) -> ModuleType:
    """Import the file that holds a claim."""
    spec = importlib.util.spec_from_file_location(f"proofs_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def prove(task: Task) -> Verdict:
    """Try one claim."""
    path = task.root / task.path
    module = load(path)
    claim = cast("FunctionType", getattr(module, task.name))
    first = claim.__code__.co_firstlineno
    used = words(ast.parse(path.read_text(encoding="utf-8")), task.name)
    found = functions(module, used, task.root)
    changed = break_function(found, task.root, task.fault) if task.fault else ""
    hints = typing.get_type_hints(claim)
    inputs = list(inspect.signature(claim).parameters)
    if bare := [name for name in inputs if name not in hints]:
        return Verdict(Answer.BROKEN, first, f"`{bare[0]}` has no type")
    values = [choices(hints[name]) for name in inputs]
    listed = [value for value in values if value is not None]
    count = 1
    for value in listed:
        count *= len(value)
    engage_auditwall()
    if len(listed) == len(values) and count <= MOST_COMBINATIONS:
        verdict = try_all(claim, listed)
    else:
        verdict = solve(claim, task.patience)
    line = first if verdict.answer is not Answer.FALSE else verdict.line
    return Verdict(verdict.answer, line, changed or verdict.text, frozenset(found))


def work(task: Task) -> Verdict:
    """Try one claim, and turn anything that goes wrong into an answer."""
    begun = time.monotonic()
    os.chdir(task.root)
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(path) for path in sorted(task.root.glob("packages/*/src"))]
    faulthandler.dump_traceback_later(task.patience * HANG, exit=True)
    try:
        return replace(prove(task), seconds=time.monotonic() - begun)
    except BaseException as error:  # noqa: BLE001 - `SystemExit` would end the whole check
        return Verdict(Answer.BROKEN, 1, spelled(error), seconds=time.monotonic() - begun)
    finally:
        faulthandler.cancel_dump_traceback_later()
