"""Break functions on purpose, one small fault at a time.

A fault replaces one piece of a function: a comparison is reversed, a `+` becomes a `-`, a
constant changes, a `raise` disappears. A stub replaces the whole body with a plain `return`.
Nothing here runs the code; `worker` does that.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, override

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path
    from types import CodeType

FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
BLOCK = (ast.stmt, ast.excepthandler, ast.match_case)
ARITHMETIC: dict[type[ast.operator], type[ast.operator]] = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.Div,
    ast.Div: ast.Mult,
    ast.Pow: ast.Mult,
    ast.FloorDiv: ast.Mult,
    ast.Mod: ast.Mult,
}
# Calls whose arguments may change freely: what they say is for people, or never runs.
QUIET = {"debug", "info", "warning", "error", "exception", "critical", "assert_never"}
EMPTY = {
    "None": ["None"],
    "bool": ["True", "False"],
    "int": ["0", "1"],
    "float": ["0.0", "1.0"],
    "str": ["''", "'x'"],
    "bytes": ["b''"],
    "list": ["[]"],
    "tuple": ["()"],
    "dict": ["{}"],
    "set": ["set()"],
    "frozenset": ["frozenset()"],
}
LONGEST_TEXT = 60
UNITS = "packages/*/src/**/units.py"

type Function = ast.FunctionDef | ast.AsyncFunctionDef
type Place = tuple[str, str, int]  # the file, qualified name and first line of a function


def swaps(*pairs: tuple[str, str]) -> dict[type[ast.cmpop], type[ast.cmpop]]:
    """Map each comparison of a pair to the other one."""

    def kind(symbol: str) -> type[ast.cmpop]:
        comparison = ast.parse(f"0 {symbol} 0", mode="eval").body
        if not isinstance(comparison, ast.Compare):
            raise TypeError(f"{symbol} compares nothing")
        return type(comparison.ops[0])

    kinds = [(kind(one), kind(other)) for one, other in pairs]
    return {**dict(kinds), **{other: one for one, other in kinds}}


REVERSED = swaps(("==", "!="), ("in", "not in"), ("is", "is not"), ("<", ">="), (">", "<="))
MOVED = swaps(("<", "<="), (">", ">="))


class Kind(Enum):
    """What a fault replaces."""

    STUB = auto()  # the whole body
    RAISE = auto()  # a `raise`, which may never go unnoticed
    CODE = auto()  # any other piece of the body
    DEFAULT = auto()  # the default value of a parameter


@dataclass(frozen=True)
class Target:
    """One function to break."""

    path: str
    name: str
    line: int  # of its first decorator, as in `co_firstlineno`
    end: int
    position: int  # among the functions of its file

    @property
    def public(self) -> bool:
        """Whether other modules are meant to call it by name."""
        return not any(part.startswith("_") for part in self.name.split("."))


@dataclass(frozen=True)
class Fault:
    """One way to break a function, described by where it is and what replaces it."""

    target: Target
    kind: Kind
    place: int  # a node in walk order, or the position of a default
    choice: int = 0  # which of the replacements
    stub: str = ""  # what a stub returns


@dataclass(frozen=True)
class Seeded:
    """A fault, ready to be put into the running program."""

    line: int
    text: str
    module: CodeType | None = None  # the whole module, compiled with the fault in it
    default: object = None  # the new value, if the fault is in a default


def last_name(node: ast.AST) -> str:
    """Give the last part of a name such as `a.b.c`, looking through a call or subscript."""
    if isinstance(node, ast.Call):
        return last_name(node.func)
    if isinstance(node, ast.Subscript):
        return last_name(node.value)
    if isinstance(node, ast.Attribute):
        return node.attr
    return node.id if isinstance(node, ast.Name) else ""


def is_empty(function: Function) -> bool:
    """Tell whether a function only declares something, so that there is nothing to break."""
    if {last_name(d) for d in function.decorator_list} & {"overload", "abstractmethod"}:
        return True
    return all(
        isinstance(s, ast.Pass)
        or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
        or (isinstance(s, ast.Raise) and s.exc and last_name(s.exc) == "NotImplementedError")
        for s in function.body
    )


def is_unfinished(function: Function) -> bool:
    """Tell whether a function has nothing but a docstring and `raise NotImplementedError`."""
    body = function.body[1:] if ast.get_docstring(function) is not None else function.body
    return [ast.unparse(statement) for statement in body] == ["raise NotImplementedError"]


def functions(tree: ast.Module) -> Iterator[tuple[str, Function]]:
    """List every function and method of a module, but not functions inside functions."""
    pending: list[tuple[str, ast.AST]] = [("", tree)]
    while pending:
        prefix, node = pending.pop()
        if isinstance(node, FUNCTION):
            if not is_empty(node):
                yield prefix + node.name, node
            continue
        if isinstance(node, ast.ClassDef):
            if any(last_name(base) == "Protocol" for base in node.bases):
                continue
            prefix += f"{node.name}."
        inner = [child for child in ast.iter_child_nodes(node) if isinstance(child, BLOCK)]
        pending += [(prefix, child) for child in reversed(inner)]


# --- What can replace what --------------------------------------------------------------------


def changed_constant(value: object) -> list[ast.AST]:
    """Give a different value of the same type."""
    match value:
        case bool():
            return [ast.Constant(value=not value)]
        case int():
            return [ast.Constant(value=value + 1)]
        case float():
            return [ast.Constant(value=value * 2 if value else 1.0)]
        case str():
            return [ast.Constant(value=value + "!")]
        case _:
            return []


def counts(node: ast.Compare) -> bool:
    """Tell whether a comparison is between whole numbers, where the edge itself matters.

    Two floats are almost never equal, so there `<` and `<=` are usually the same program.
    """
    return any(
        (isinstance(side, ast.Constant) and type(side.value) is int) or last_name(side) == "len"
        for side in (node.left, *node.comparators)
    )


def replaced[Node: ast.AST](node: Node, **changes: object) -> Node:
    """Copy a piece of code with some of its parts changed."""
    return type(node)(**{**vars(node), **changes})


def changed_comparison(node: ast.Compare) -> list[ast.AST]:
    """Reverse each comparison of a chain, and move its edge if that matters."""
    tables = [REVERSED, MOVED] if counts(node) else [REVERSED]
    return [
        replaced(node, ops=[*node.ops[:n], table[type(op)](), *node.ops[n + 1 :]])
        for n, op in enumerate(node.ops)
        for table in tables
        if type(op) in table
    ]


def replacements(node: ast.AST) -> list[ast.AST]:
    """List what a node can become. `pass` stands for removing it."""
    found: list[ast.AST] = []
    match node:
        case ast.Compare():
            found = changed_comparison(node)
        case ast.BinOp(op=ast.MatMult()):
            found = [replaced(node, left=node.right, right=node.left)]
        case ast.BinOp() | ast.AugAssign() if type(node.op) in ARITHMETIC:
            found = [replaced(node, op=ARITHMETIC[type(node.op)]())]
        case ast.BoolOp():
            other = ast.Or() if isinstance(node.op, ast.And) else ast.And()
            found = [replaced(node, op=other)]
        case ast.UnaryOp(op=ast.Not() | ast.USub()):
            found = [node.operand]
        case ast.Constant():
            found = changed_constant(node.value)
        case ast.If():
            found = [replaced(node, test=ast.Constant(value=v)) for v in (False, True)]
        case ast.IfExp():
            found = [node.orelse, node.body]
        case ast.Raise() | ast.Expr(value=ast.Call() | ast.Await()):
            found = [ast.Pass()]
        case ast.Attribute(attr="T"):
            found = [node.value]
        case _:
            pass
    return found


def unbroken(node: ast.AST) -> list[ast.AST]:
    """List the parts of a node that no test can be expected to check."""
    found: list[ast.AST] = []
    match node:
        case ast.Raise():
            found = list(ast.iter_child_nodes(node))
        case ast.Expr(value=ast.Constant()):
            found = [node]
        case ast.Expr(value=ast.Call() as call) if last_name(call) in QUIET:
            found = [node]
        case ast.Call() if last_name(node) in QUIET:
            found = [node]
        case ast.Call() if last_name(node) == "cast":
            found = [*node.args[:1]]
        case ast.AnnAssign():
            found = [node.annotation]
        case ast.FunctionDef() | ast.AsyncFunctionDef():
            returns = [node.returns] if node.returns else []
            found = [*node.decorator_list, node.args, *returns, *node.type_params]
        case _:
            pass
    return found


def pieces(function: Function) -> Iterator[tuple[int, ast.AST]]:
    """List every node of a function that may be broken, with its place in walk order."""
    skipped: set[int] = set()
    for place, node in enumerate(ast.walk(function)):
        skipped |= {id(inner) for part in unbroken(node) for inner in ast.walk(part)}
        if id(node) not in skipped:
            yield place, node


def defaults(function: Function) -> list[ast.expr | None]:
    """List the default values of a function: first the positional ones, then the others."""
    return [*function.args.defaults, *function.args.kw_defaults]


def first_line(function: Function) -> int:
    """Give the line where a function starts for Python, which is that of its first decorator."""
    return min([function.lineno, *(d.lineno for d in function.decorator_list)])


def unit_types(root: Path) -> dict[str, str]:
    """Map every unit to the plain number behind it."""
    found: dict[str, str] = {}
    for path in root.glob(UNITS):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            match node:
                case ast.TypeAlias(name=ast.Name(id=name), value=ast.Name(id=number)):
                    found[name] = number
                case ast.Assign(
                    targets=[ast.Name(id=name)],
                    value=ast.Call(func=ast.Name(id="NewType"), args=[_, ast.Name(id=number)]),
                ):
                    found[name] = number
                case _:
                    pass
    return found


def is_plain(function: Function, value: str, units: dict[str, str]) -> bool:
    """Tell whether a function already does nothing but return some plain value."""
    documented = ast.get_docstring(function) is not None
    last = function.body[-1]
    if len(function.body) != 1 + documented or not isinstance(last, ast.Return):
        return False
    real = last.value or ast.Constant(value=None)
    if isinstance(real, ast.Call) and last_name(real) in units and len(real.args) == 1:
        real = real.args[0]
    if ast.unparse(real) == value:
        return True
    plain = ast.parse(value, mode="eval").body
    return (
        isinstance(real, ast.Constant)
        and isinstance(plain, ast.Constant)
        and real.value == plain.value
    )


def stubs(function: Function, units: dict[str, str]) -> list[str]:
    """List plain values of the right type, where the type is known, to return instead."""
    returned = function.returns
    if returned is None:
        return ["None"]
    kind = ast.unparse(returned)
    arguments = function.args
    same = [
        a.arg
        for a in (*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs)
        if a.annotation and ast.unparse(a.annotation) == kind
    ]
    name = last_name(returned) or kind
    values = EMPTY.get(units.get(name, name), same[:1] or ["None"])
    return [value for value in values if not is_plain(function, value, units)]


def plan(root: Path, paths: list[str]) -> list[tuple[Target, list[Fault]]]:
    """List every function in some files with every fault it can have, in a fixed order."""
    found: list[tuple[Target, list[Fault]]] = []
    units = unit_types(root)
    for path in paths:
        tree = ast.parse((root / path).read_text(encoding="utf-8"))
        for position, (name, node) in enumerate(functions(tree)):
            end = node.end_lineno or node.lineno
            target = Target(path, name, first_line(node), end, position)
            faults = [Fault(target, Kind.STUB, 0, stub=value) for value in stubs(node, units)]
            faults += [
                Fault(target, Kind.RAISE if isinstance(piece, ast.Raise) else Kind.CODE, place, n)
                for place, piece in pieces(node)
                for n in range(len(replacements(piece)))
            ]
            faults += [
                Fault(target, Kind.DEFAULT, place, n)
                for place, value in enumerate(defaults(node))
                if isinstance(value, ast.Constant)
                for n in range(len(replacements(value)))
            ]
            found.append((target, faults))
    return found


# --- Putting a fault into a module ------------------------------------------------------------


class Swap(ast.NodeTransformer):
    """Replace one node of a tree."""

    def __init__(self, old: ast.AST, new: ast.AST) -> None:
        """Remember what to replace, and with what."""
        self.old = old
        self.new = new

    @override
    def visit(self, node: ast.AST) -> ast.AST:
        """Replace the node, or look inside it."""
        return self.new if node is self.old else self.generic_visit(node)


class Undeclared(ast.NodeTransformer):
    """Remove `global` and `nonlocal`, which may not be repeated."""

    @override
    def visit(self, node: ast.AST) -> ast.AST:
        """Remove the node, or look inside it."""
        if isinstance(node, ast.Global | ast.Nonlocal):
            return ast.copy_location(ast.Pass(), node)
        return self.generic_visit(node)


def shown(node: ast.AST) -> str:
    """Spell out the first line of some code."""
    line = ast.unparse(node).partition("\n")[0]
    return line if len(line) <= LONGEST_TEXT else f"{line[: LONGEST_TEXT - 3]}..."


def seed(source: str, path: str, fault: Fault) -> Seeded:
    """Put a fault into the source of a module."""
    tree = ast.parse(source)
    function = next(
        node for n, (_, node) in enumerate(functions(tree)) if n == fault.target.position
    )
    if fault.kind is Kind.DEFAULT:
        value = defaults(function)[fault.place]
        new = replacements(value)[fault.choice] if value else None
        if not isinstance(value, ast.Constant) or not isinstance(new, ast.Constant):
            raise TypeError("only plain default values are broken")
        text = f"default `{shown(value)}` became `{shown(new)}`"
        return Seeded(value.lineno, text, default=new.value)
    # The old body stays behind as dead code. The function then uses the same outer variables
    # as before, and stays a generator if it was one; otherwise it could not be swapped.
    dead = ast.If(test=ast.Constant(value=False), body=copy.deepcopy(function.body), orelse=[])
    Undeclared().visit(dead)
    if fault.kind is Kind.STUB:
        value = fault.stub
        line, text = function.lineno, f"the whole body became `return {value}`"
        result = ast.Return(value=ast.parse(value, mode="eval").body)
        function.body = [ast.copy_location(result, function)]
    else:
        node = next(n for place, n in enumerate(ast.walk(function)) if place == fault.place)
        new = replacements(node)[fault.choice]
        line = getattr(node, "lineno", function.lineno)
        change = "was removed" if isinstance(new, ast.Pass) else f"became `{shown(new)}`"
        text = f"`{shown(node)}` {change}"
        Swap(node, ast.copy_location(new, node)).visit(function)
    function.body.append(dead)
    ast.fix_missing_locations(tree)
    return Seeded(line, text, compile(tree, path, "exec", dont_inherit=True))
