"""Rules for what code in packages/ must say about itself.

    python tools/codecheck/specs.py [ROOT]

SPEC  Docstrings are specifications. A public function describes every input, its result and
      every error it raises; a public dataclass describes every field. Any function that goes on
      with a stand-in, when something is missing or fails, says so under `Defaults:`.
STUB  A function that is not written yet has nothing but its docstring and
      `raise NotImplementedError`. The checks leave such functions out, so nothing else may use it.
UNIT  Numbers carry their unit in their type, so a bare `float` is not allowed as a type.

Each message says how to fix the problem. The exit code is 0 when nothing was found, 1 when
something was, and 2 when there was nothing to check.
"""

from __future__ import annotations

import ast
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

# `python -P` leaves out this file's own directory, so that nothing there can hide a library.
sys.path.append(str(Path(__file__).resolve().parents[1]))

from codecheck.faults import FUNCTION, Function, is_unfinished, last_name
from codecheck.rules import Finding, Module, load, own_nodes
from codecheck.scope import SOURCES

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

UNITS = "units.py"  # the one file that may build types from a bare `float`
SPECIAL = {"__init__", "__post_init__", "__call__"}  # called by users of a class, if not by name
RECORDS = {"NamedTuple", "TypedDict"}  # classes that hold fields, like a dataclass
PLAIN = {"Returns", "Yields", "Defaults"}  # sections that hold text instead of a list
SECTIONS = PLAIN | {"Args", "Attributes", "Raises"}
NUMBERS = {"float", "complex", "floating", "float16", "float32", "float64", "longdouble"}
ARRAYS = {"NDArray", "ndarray"}
FALLBACKS = {"get": 2, "pop": 2, "next": 2, "getattr": 3}  # arguments if one is a stand-in
LEAST_NEW_WORDS = 2
SHORTEST_STEM = 3
ENDINGS = ("ing", "ies", "ed", "es", "s", "e", "y")
# Words that say nothing about the one thing they describe.
FILLER = """
a an the this that these those of for to in on and or is are be as with by from it its which will
value values given used using use object instance variable parameter argument input output result
return returns get gets set sets do does perform performs compute computes calculate calculates
handle handles process processes function method class data specified current new optional default
float int str string bool boolean list dict tuple array number manager factory helper
initialize initializes create creates module
"""


@dataclass(frozen=True)
class Doc:
    """A docstring, taken apart."""

    summary: str = ""
    sections: dict[str, dict[str, str]] = field(default_factory=dict[str, dict[str, str]])

    def entries(self, section: str) -> dict[str, str]:
        """Give the entries of a section by name; plain text has an empty name."""
        return self.sections.get(section, {})


@dataclass(frozen=True)
class Item:
    """A function or class, and where it was defined."""

    name: str  # with the names of the classes around it
    node: Function | ast.ClassDef
    owner: ast.ClassDef | None = None

    @property
    def public(self) -> bool:
        """Whether other modules are meant to use it."""
        return all(not part.startswith("_") or part in SPECIAL for part in self.name.split("."))


def read_doc(node: Function | ast.ClassDef) -> Doc:
    """Take a docstring apart into its summary and sections."""
    lines = (ast.get_docstring(node) or "").splitlines()
    doc = Doc(lines[0] if lines else "")
    section, entry = "", ""
    for line in lines[1:]:
        content = line.strip()
        indent = len(line) - len(line.lstrip())
        if content and not indent:
            section, entry = content.removesuffix(":") if content.endswith(":") else "", ""
            if section in SECTIONS:
                doc.sections[section] = {}
        elif content and section in SECTIONS:
            entries = doc.sections[section]
            named = re.match(r"\*{0,2}([\w.]+)(?: \([^)]*\))?:(?:\s+|$)(.*)", content)
            if named and section not in PLAIN and indent == first_indent(lines):
                entry, content = named[1], named[2]
            entries[entry] = f"{entries.get(entry, '')} {content}".strip()
    return doc


def first_indent(lines: list[str]) -> int:
    """Measure how far the entries of sections are indented."""
    indented = [line for line in lines if line[:1].isspace() and line.strip()]
    return min((len(line) - len(line.lstrip()) for line in indented), default=0)


def items(tree: ast.Module) -> Iterator[Item]:
    """List every class and function, but not what is defined inside a function."""
    pending: list[tuple[str, ast.ClassDef | None, ast.AST]] = [("", None, tree)]
    while pending:
        prefix, owner, node = pending.pop()
        if isinstance(node, (*FUNCTION, ast.ClassDef)):
            yield Item(prefix + node.name, node, owner)
            if not isinstance(node, ast.ClassDef):
                continue
            prefix, owner = f"{prefix}{node.name}.", node
        pending += [(prefix, owner, child) for child in ast.iter_child_nodes(node)]


# --- Descriptions that say something ----------------------------------------------------------


def stem(word: str) -> str:
    """Cut off a common ending, so that `tracks` and `tracking` count as the same word."""
    for ending in ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= SHORTEST_STEM:
            return word.removesuffix(ending)
    return word


def words(text: str) -> set[str]:
    """List the words of a description or a name, without their endings."""
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return {stem(word) for word in re.findall(r"[a-z]+|\d+", spaced.lower())}


def new_words(text: str, *names: str) -> int:
    """Count the words a description adds to the names around it."""
    known = words(FILLER).union(*(words(name) for name in names))
    return len(words(text) - known)


# --- SPEC -------------------------------------------------------------------------------------


def listed(section: str, name: str, wanted: list[str], doc: Doc) -> Iterator[str]:
    """Compare a section with the names it must describe."""
    given = doc.entries(section)
    if list(given) != wanted:
        names = ", ".join(f"`{one}`" for one in wanted)
        if wanted:
            yield f"`{section}:` of `{name}` must describe exactly {names}, in this order"
        else:
            yield f"`{name}` has nothing to list under `{section}:`; remove that section"
    for entry in wanted:
        if entry in given and not new_words(given[entry], entry):
            yield (
                f"the description of `{entry}` in `{name}` only repeats its name; "
                "say what it means, its range or its reference frame"
            )


def summarized(item: Item, doc: Doc) -> Iterator[str]:
    """Check that there is a docstring and that its first line says something."""
    if not doc.summary:
        yield f"`{item.name}` has no docstring"
    elif new_words(doc.summary, item.name) < LEAST_NEW_WORDS:
        yield f"the summary of `{item.name}` only repeats its name; say what the name does not"


def fields(node: ast.ClassDef) -> list[str]:
    """List the public fields of a class, in order."""
    return [
        statement.target.id
        for statement in node.body
        if isinstance(statement, ast.AnnAssign)
        and isinstance(statement.target, ast.Name)
        and not statement.target.id.startswith("_")
        and last_name(statement.annotation) != "ClassVar"
    ]


def class_spec(item: Item, node: ast.ClassDef) -> Iterator[str]:
    """Check the docstring of a public class."""
    doc = read_doc(node)
    yield from summarized(item, doc)
    is_record = {last_name(base) for base in node.bases} & RECORDS
    if doc.summary and (is_record or "dataclass" in decorators(node)):
        yield from listed("Attributes", item.name, fields(node), doc)


def decorators(node: Function | ast.ClassDef) -> set[str]:
    """Name the decorators of a function or class."""
    return {last_name(decorator) for decorator in node.decorator_list}


def parameters(item: Item, node: Function) -> list[str]:
    """List the parameters a caller gives, in order."""
    a = node.args
    given = [*a.posonlyargs, *a.args, a.vararg, *a.kwonlyargs, a.kwarg]
    names = [argument.arg for argument in given if argument]
    is_method = item.owner is not None and "staticmethod" not in decorators(node)
    return names[1:] if is_method else names


def result_section(node: Function) -> str:
    """Name the section that must describe what a function gives back, if any."""
    if any(isinstance(inner, ast.Yield | ast.YieldFrom) for inner in own_nodes(node)):
        return "Yields"
    returned = ast.unparse(node.returns) if node.returns else "None"
    return "" if returned.rpartition(".")[2] in {"None", "Never", "NoReturn"} else "Returns"


def raised(node: Function) -> set[str]:
    """Name the exceptions a function raises itself. A variable that holds one has no name."""
    named = {
        last_name(inner.exc)
        for inner in own_nodes(node)
        if isinstance(inner, ast.Raise) and inner.exc
    }
    return {name for name in named if name[:1].isupper()}


def function_spec(item: Item, node: Function) -> Iterator[str]:
    """Check the docstring of a public function or method."""
    doc = read_doc(node)
    yield from summarized(item, doc)
    marks = decorators(node)
    if not doc.summary or marks & {"property", "cached_property", "setter", "deleter"}:
        return
    yield from listed("Args", item.name, parameters(item, node), doc)
    if section := result_section(node):
        described = " ".join(doc.entries(section).values())
        if not described:
            yield (
                f"`{item.name}` needs a `{section}:` section; say what the value means, "
                "its range, and what it is when there is nothing to give"
            )
        elif new_words(described, item.name) < LEAST_NEW_WORDS:
            yield (
                f"`{section}:` of `{item.name}` adds nothing to the name; "
                "say what range, special case or guarantee to expect"
            )
    if is_unfinished(node):
        return
    documented = {name.rpartition(".")[2] for name in doc.entries("Raises")}
    for name in sorted(raised(node) - documented):
        yield f"`{item.name}` raises `{name}`; add `{name}: If ...` under `Raises:`"


def stand_ins(node: Function) -> Iterator[ast.expr | ast.excepthandler]:
    """Find where a function goes on although something was missing or failed."""
    for inner in ast.walk(node):
        if isinstance(inner, ast.ExceptHandler):
            if not any(isinstance(part, ast.Raise) for part in ast.walk(inner)):
                yield inner
        elif isinstance(inner, ast.Call):
            name = last_name(inner)
            given = [*inner.args, *(k.value for k in inner.keywords if k.arg == "default")]
            is_stand_in = len(given) == FALLBACKS.get(name) and ast.unparse(given[-1]) != "None"
            if name == "suppress" or is_stand_in:
                yield inner


def specs(module: Module) -> Iterator[Finding]:
    """Check every docstring of a module."""
    for item in items(module.tree):
        node = item.node
        problems: Iterable[str] = ()
        if isinstance(node, ast.ClassDef):
            problems = class_spec(item, node) if item.public else ()
        elif item.public and not decorators(node) & {"override", "overload"}:
            problems = function_spec(item, node)
        for problem in problems:
            yield Finding(module.path, node.lineno, "SPEC", problem)
        if isinstance(node, ast.ClassDef) or read_doc(node).entries("Defaults"):
            continue
        if found := min((s.lineno for s in stand_ins(node)), default=0):
            message = (
                f"`{item.name}` goes on when something is missing or fails; raise instead, or add "
                "`Defaults:` to say what is used, when, and how a caller can tell"
            )
            yield Finding(module.path, found, "SPEC", message)


# --- STUB -------------------------------------------------------------------------------------


def unfinished(tree: ast.Module) -> list[Function]:
    """List the functions that are not written yet."""
    return [n for n in ast.walk(tree) if isinstance(n, FUNCTION) and is_unfinished(n)]


def stubs(module: Module) -> Iterator[Finding]:
    """Report `NotImplementedError` anywhere else than as the whole body of a function."""
    allowed = {id(part) for node in unfinished(module.tree) for part in ast.walk(node.body[-1])}
    for node in ast.walk(module.tree):
        if not isinstance(node, ast.Name | ast.Attribute) or id(node) in allowed:
            continue
        if last_name(node) == "NotImplementedError":
            message = "use `NotImplementedError` only as the whole body of an unfinished function"
            yield Finding(module.path, getattr(node, "lineno", 1), "STUB", message)


# --- UNIT -------------------------------------------------------------------------------------


def types(tree: ast.Module) -> Iterator[tuple[str, ast.expr]]:
    """List every place where a module writes a type, with what the type is for."""
    for node in ast.walk(tree):
        if isinstance(node, ast.arg) and node.annotation:
            yield f"`{node.arg}`", node.annotation
        elif isinstance(node, ast.AnnAssign):
            yield f"`{ast.unparse(node.target)}`", node.annotation
        elif isinstance(node, FUNCTION) and node.returns:
            yield f"the result of `{node.name}`", node.returns
        elif isinstance(node, ast.TypeAlias):
            yield f"`{ast.unparse(node.name)}`", node.value
        elif isinstance(node, ast.TypeVar) and node.bound:
            yield f"`{node.name}`", node.bound
        elif isinstance(node, ast.Assign):
            # `Angle = float` and `Angle = NewType("Angle", float)` name a type as well.
            value = node.value
            name = f"`{ast.unparse(node.targets[0])}`"
            if isinstance(value, ast.Name | ast.Attribute | ast.Subscript):
                yield name, value
            elif isinstance(value, ast.Call) and last_name(value) in {"NewType", "TypeVar"}:
                yield from ((name, argument) for argument in value.args)


def bare_number(annotation: ast.expr) -> str:
    """Find a number type without a unit. An array may name one; its docstring says the units."""
    pending: list[ast.AST] = [annotation]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Subscript) and last_name(node.value) in ARRAYS:
            continue
        if isinstance(node, ast.Name | ast.Attribute) and last_name(node) in NUMBERS:
            return ast.unparse(node)
        pending += ast.iter_child_nodes(node)
    return ""


def units(module: Module) -> Iterator[Finding]:
    """Find numbers whose type does not say their unit."""
    if Path(module.path).name == UNITS:
        return
    for what, annotation in types(module.tree):
        if number := bare_number(annotation):
            message = (
                f"{what} uses a bare `{number}`; give it a unit from `{UNITS}`, such as `Seconds`, "
                "or `Unitless` for a ratio. If the unit is missing there, ask for it"
            )
            yield Finding(module.path, annotation.lineno, "UNIT", message)


# --- Running ----------------------------------------------------------------------------------


def check(root: Path) -> tuple[list[Finding], int]:
    """Check every source file under a repository root; return the findings and file count."""
    modules = [load(root, path) for path in sorted(root.glob(SOURCES))]
    found = [f for m in modules for f in (*specs(m), *stubs(m), *units(m))]
    return sorted(found), len(modules)


def main(arguments: list[str]) -> int:
    """Print every finding and return the exit code."""
    found, count = check(Path(arguments[0] if arguments else ".").resolve())
    for finding in found:
        print(finding)
    print(f"{len(found)} problems in {count} files")
    if not count:
        return 2
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
