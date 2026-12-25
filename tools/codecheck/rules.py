"""Rules for the code in packages/ and tests/ that ruff and pyrefly cannot express.

    python tools/codecheck/rules.py [ROOT]

TEXT   No comments, and no strings used as comments.
LOOP   No `while`, no endless iterator, no loop that feeds itself.
RECUR  No function that reaches itself through calls.
COPY   No function that repeats the body of another.

Each message says how to fix the problem. The exit code is 0 when nothing was found, 1 when
something was, and 2 when there was nothing to check.
"""

from __future__ import annotations

import ast
import io
import sys
import tokenize
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, override

if TYPE_CHECKING:
    from collections.abc import Iterator

SOURCES = ("packages/*/src/**/*.py", "packages/*/tests/**/*.py", "tests/**/*.py")
BOUNDED = "loop over `range(limit)` and raise after the loop if the work is not done"
LARGEST_BOUND = 10_000_000
LARGEST_EXPONENT = 64
SMALLEST_COPY = 30  # syntax nodes; shorter bodies are often alike by chance
GROWERS = {"append", "appendleft", "extend", "insert", "add", "update"}
RUNS_FOREVER = {"run_forever", "serve_forever"}

type Function = ast.FunctionDef | ast.AsyncFunctionDef
type Graph = dict[str, set[str]]


@dataclass(frozen=True, order=True)
class Finding:
    """One broken rule at one place."""

    path: str
    line: int
    rule: str
    message: str

    def __str__(self) -> str:
        """Format the finding as one line that editors can link to."""
        return f"{self.path}:{self.line}: {self.rule} {self.message}"


@dataclass(frozen=True)
class Scope:
    """A function or a module-level name, as a node of the call graph."""

    name: str
    node: ast.AST
    owner: str = ""  # the class a method belongs to
    parent: Scope | None = None
    local: frozenset[str] = frozenset()  # variables that hide outer names
    nested: dict[str, str] = field(default_factory=dict[str, str])


@dataclass(frozen=True)
class Module:
    """One parsed file."""

    path: str
    name: str
    source: str
    tree: ast.Module
    imports: dict[str, str]

    @property
    def is_test(self) -> bool:
        """Whether the file holds tests."""
        return "tests" in Path(self.path).parts


def load(root: Path, path: Path) -> Module:
    """Read and parse one file."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(path))
    relative = path.relative_to(root)
    parts = relative.with_suffix("").parts
    if "src" in parts:
        parts = parts[parts.index("src") + 1 :]
    imports: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imports |= {a.asname or a.name: f"{node.module}.{a.name}" for a in node.names}
        elif isinstance(node, ast.Import):
            imports |= {a.asname: a.name for a in node.names if a.asname}
            imports |= {a.name.split(".")[0]: a.name.split(".")[0] for a in node.names}
    name = ".".join(parts).removesuffix(".__init__")
    return Module(relative.as_posix(), name, source, tree, imports)


def dotted(node: ast.AST) -> str:
    """Spell out `a.b.c`, or nothing if the expression is not a plain dotted name."""
    names: list[str] = []
    while isinstance(node, ast.Attribute):
        names.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(names)]) if isinstance(node, ast.Name) else ""


def origin(module: Module, node: ast.AST) -> str:
    """Spell out a dotted name with its import resolved, so renaming hides nothing."""
    first, dot, rest = dotted(node).partition(".")
    return f"{module.imports.get(first, first)}{dot}{rest}"


# --- TEXT -------------------------------------------------------------------------------------


def text(module: Module) -> Iterator[Finding]:
    """Find comments and strings that do nothing."""
    for token in tokenize.generate_tokens(io.StringIO(module.source).readline):
        if token.type == tokenize.COMMENT:
            message = "comments are not allowed; say it with a name, or in the docstring"
            yield Finding(module.path, token.start[0], "TEXT", message)
    docstrings = {
        id(node.body[0])
        for node in ast.walk(module.tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        and node.body
    }
    for node in ast.walk(module.tree):
        if not isinstance(node, ast.Expr) or id(node) in docstrings:
            continue
        value = node.value
        if isinstance(value, ast.JoinedStr) or (
            isinstance(value, ast.Constant) and isinstance(value.value, str | bytes)
        ):
            message = "this string does nothing, so it is a comment; remove it"
            yield Finding(module.path, node.lineno, "TEXT", message)


# --- LOOP -------------------------------------------------------------------------------------


def constant(node: ast.AST) -> int | None:
    """Work out a whole number written with literals, `*` and `**`, or give up."""
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if not isinstance(node, ast.BinOp):
        return None
    left, right = constant(node.left), constant(node.right)
    if left is None or right is None:
        return None
    if isinstance(node.op, ast.Mult):
        return left * right
    if isinstance(node.op, ast.Pow) and 0 <= right <= LARGEST_EXPONENT:
        return int(left**right)
    return None


def endless_call(module: Module, node: ast.Call) -> str:
    """Say what is wrong with a call that never ends, or nothing."""
    name = origin(module, node.func)
    count = len(node.args) + len(node.keywords)
    if name in {"itertools.count", "itertools.cycle"} or (
        name == "itertools.repeat" and count == 1
    ):
        return f"`{name}` never ends; {BOUNDED}"
    if name == "iter" and count > 1:
        return f"`iter` with a sentinel may never end; {BOUNDED}"
    if name in {"range", "itertools.repeat"}:
        bounds = [constant(a) or 0 for a in [*node.args, *(k.value for k in node.keywords)]]
        if max(bounds, default=0) > LARGEST_BOUND:
            return f"a bound above {LARGEST_BOUND:,} never ends in practice; use the real limit"
    if isinstance(node.func, ast.Attribute) and node.func.attr in RUNS_FOREVER:
        return f"`{node.func.attr}` is an endless loop; do the work in the main loop's ticks"
    return ""


def loops(module: Module) -> Iterator[Finding]:
    """Find loops that have no limit."""
    for node in ast.walk(module.tree):
        if isinstance(node, ast.While):
            yield Finding(module.path, node.lineno, "LOOP", f"`while` is not allowed; {BOUNDED}")
        elif isinstance(node, ast.Call) and (problem := endless_call(module, node)):
            yield Finding(module.path, node.lineno, "LOOP", problem)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            if node.name in {"__next__", "__anext__"}:
                message = "a hand-written iterator can be endless; use a generator with a `for`"
                yield Finding(module.path, node.lineno, "LOOP", message)
        elif isinstance(node, ast.For | ast.AsyncFor):
            source = ast.dump(node.iter)
            for call in (c for part in node.body for c in ast.walk(part)):
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr in GROWERS
                    and ast.dump(call.func.value) == source
                ):
                    message = f"this loop adds to what it loops over; {BOUNDED}"
                    yield Finding(module.path, call.lineno, "LOOP", message)


# --- RECUR ------------------------------------------------------------------------------------


def own_nodes(function: ast.AST) -> Iterator[ast.AST]:
    """Walk a function without entering the functions and classes defined inside it."""
    is_function = isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef)
    pending: list[ast.AST] = list(function.body) if is_function else [function]
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            pending += ast.iter_child_nodes(node)


def function_scope(node: Function, name: str, owner: str, parent: Scope | None) -> Scope:
    """Describe a function: its own variables and the functions defined in it."""
    inside = list(own_nodes(node))
    shared = {n for i in inside if isinstance(i, ast.Global | ast.Nonlocal) for n in i.names}
    arguments = {a.arg for a in ast.walk(node.args) if isinstance(a, ast.arg)}
    stored = {i.id for i in inside if isinstance(i, ast.Name) and isinstance(i.ctx, ast.Store)}
    nested = {
        i.name: f"{name}.{i.name}"
        for i in inside
        if isinstance(i, ast.FunctionDef | ast.AsyncFunctionDef)
    }
    return Scope(name, node, owner, parent, frozenset((arguments | stored) - shared), nested)


def scopes(module: Module) -> Iterator[Scope]:
    """List every function, and every module-level name that may hold one."""
    pending: list[tuple[ast.AST, str, str, Scope | None]] = [
        (node, module.name, "", None) for node in module.tree.body
    ]
    while pending:
        node, prefix, owner, parent = pending.pop()
        if isinstance(node, ast.ClassDef):
            name = f"{prefix}.{node.name}"
            pending += [(inner, name, name, parent) for inner in node.body]
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            scope = function_scope(node, f"{prefix}.{node.name}", owner, parent)
            yield scope
            pending += [
                (inner, scope.name, owner, scope)
                for inner in own_nodes(node)
                if isinstance(inner, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
            ]
        elif isinstance(node, ast.Assign | ast.AnnAssign) and node.value and not owner:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    yield Scope(f"{prefix}.{target.id}", node.value)


def annotated(module: Module, node: ast.AST) -> dict[str, str]:
    """Map the annotated names in a class body or argument list to their classes."""
    found: dict[str, str] = {}
    for item in ast.walk(node):
        if isinstance(item, ast.arg) and item.annotation:
            found[item.arg] = resolve(module, None, item.annotation)
        elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            found[item.target.id] = resolve(module, None, item.annotation)
    return found


def resolve(module: Module, scope: Scope | None, node: ast.AST) -> str:
    """Give the full name an expression refers to, or nothing for a local variable."""
    first, dot, rest = dotted(node).partition(".")
    while scope:
        if first in scope.nested:
            return f"{scope.nested[first]}{dot}{rest}"
        if first in scope.local:
            return ""
        scope = scope.parent
    return f"{module.imports.get(first, f'{module.name}.{first}')}{dot}{rest}" if first else ""


def mentions(module: Module, scope: Scope, fields: dict[str, dict[str, str]]) -> set[str]:
    """List what a scope refers to. A function passed along may be called, so it counts."""
    types: dict[str, str] = {}
    if isinstance(scope.node, ast.FunctionDef | ast.AsyncFunctionDef):
        types = annotated(module, scope.node.args)
    found: set[str] = set()
    for node in own_nodes(scope.node):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            found.add(resolve(module, scope, node))
        elif isinstance(node, ast.Attribute):
            first, *rest = dotted(node).split(".")
            if first in {"self", "cls"} and scope.owner:
                holder = scope.owner
            else:
                holder = types.get(first, "")
            if holder and len(rest) > 1:
                holder, rest = fields.get(holder, {}).get(rest[0], ""), rest[1:]
            found.add(f"{holder}.{rest[0]}" if holder and rest else resolve(module, scope, node))
    return found


def can_run(scope: Scope) -> bool:
    """Tell functions, and values that hold a lambda, from plain values such as `x = x + 1`."""
    if isinstance(scope.node, ast.FunctionDef | ast.AsyncFunctionDef):
        return True
    return any(isinstance(node, ast.Lambda) for node in ast.walk(scope.node))


def shortest_cycle(start: str, graph: Graph) -> list[str]:
    """Find the shortest chain of calls from a function back to itself."""
    came_from = dict.fromkeys(graph[start], start)
    pending = list(came_from)
    for name in pending:
        if name == start:
            break
        for following in graph[name] - came_from.keys():
            came_from[following] = name
            pending.append(following)
    if start not in came_from:
        return []
    chain = [start, came_from[start]]
    while chain[-1] != start:
        chain.append(came_from[chain[-1]])
    return chain[::-1]


def only_cycles(graph: Graph) -> Graph:
    """Drop everything that calls nothing, again and again, until only cycles can remain."""
    callers: dict[str, set[str]] = defaultdict(set)
    for name, called in graph.items():
        for other in called:
            callers[other].add(name)
    left = {name: set(called) for name, called in graph.items()}
    pending = [name for name, called in left.items() if not called]
    while pending:
        name = pending.pop()
        del left[name]
        for caller in callers[name] & left.keys():
            left[caller].discard(name)
            if not left[caller]:
                pending.append(caller)
    return left


def recursion(modules: list[Module]) -> Iterator[Finding]:
    """Find functions that reach themselves, directly or through others."""
    known = {scope.name: (module, scope) for module in modules for scope in scopes(module)}
    fields = {
        f"{module.name}.{node.name}": annotated(module, ast.Module(node.body, []))
        for module in modules
        for node in module.tree.body
        if isinstance(node, ast.ClassDef)
    }
    graph = only_cycles(
        {
            name: mentions(module, scope, fields) & known.keys()
            for name, (module, scope) in known.items()
        }
    )
    reported: set[str] = set()
    for start in sorted(graph, key=lambda name: (isinstance(known[name][1].node, ast.expr), name)):
        module, scope = known[start]
        if start in reported or not can_run(scope):
            continue
        if cycle := shortest_cycle(start, graph):
            reported |= set(cycle)
            chain = " -> ".join(name.rpartition(".")[2] for name in cycle)
            message = f"recursion: {chain}; {BOUNDED}, keeping pending work in a list"
            yield Finding(module.path, getattr(scope.node, "lineno", 1), "RECUR", message)


# --- COPY -------------------------------------------------------------------------------------


class Renamer(ast.NodeTransformer):
    """Number the variables of a function in order, so that renaming them changes nothing."""

    def __init__(self, local: frozenset[str]) -> None:
        """Remember which names are the function's own."""
        self.numbers: dict[str, str] = {}
        self.local = local

    @override
    def visit_Name(self, node: ast.Name) -> ast.Name:
        """Replace one variable by its number."""
        if node.id not in self.local:
            return node
        number = self.numbers.setdefault(node.id, f"${len(self.numbers)}")
        return ast.Name(number, node.ctx)


def shape(scope: Scope) -> str:
    """Describe what a function does, apart from its names and docstring."""
    body: list[ast.stmt] = getattr(scope.node, "body", [])
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    if sum(1 for part in body for _ in ast.walk(part)) < SMALLEST_COPY:
        return ""
    copied = ast.parse(ast.unparse(ast.Module(body, [])))
    return ast.dump(Renamer(scope.local).visit(copied))


def copies(modules: list[Module]) -> Iterator[Finding]:
    """Find functions whose bodies are the same apart from variable names."""
    first: dict[str, str] = {}
    for module in modules:
        if module.is_test:
            continue
        for scope in sorted(scopes(module), key=lambda s: getattr(s.node, "lineno", 0)):
            name = scope.name.rpartition(".")[2]
            if isinstance(scope.node, ast.expr) or name.startswith("__"):
                continue
            body = shape(scope)
            if body and first.setdefault(body, scope.name) != scope.name:
                message = f"`{name}` repeats `{first[body]}`; call that one instead"
                yield Finding(module.path, getattr(scope.node, "lineno", 1), "COPY", message)


# --- Running ----------------------------------------------------------------------------------


def check(root: Path) -> tuple[list[Finding], int]:
    """Check every file under a repository root; return the findings and the file count."""
    paths = sorted({path for pattern in SOURCES for path in root.glob(pattern)})
    modules = [load(root, path) for path in paths]
    found = [finding for module in modules for finding in (*text(module), *loops(module))]
    return sorted([*found, *recursion(modules), *copies(modules)]), len(modules)


def main(arguments: list[str]) -> int:
    """Print every finding and return the exit code."""
    root = Path(arguments[0] if arguments else ".").resolve()
    found, count = check(root)
    for finding in found:
        print(finding)
    print(f"{len(found)} problems in {count} files")
    if not count:
        return 2
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
