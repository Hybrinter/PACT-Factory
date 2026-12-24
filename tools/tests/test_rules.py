"""Every rule must catch its bad examples and leave good code alone."""

from pathlib import Path
from textwrap import dedent

import pytest

from codecheck import rules

EXAMPLES = Path(__file__).parent / "examples"

BAD = [
    ("TEXT", "x = 1  # one\n"),
    ("TEXT", 'x = 1\n"a comment in disguise"\n'),
    ("TEXT", 'def f() -> None:\n    x = 1\n    f"{x}"\n'),
    ("LOOP", "def f() -> None:\n    while True:\n        pass\n"),
    ("LOOP", "import itertools as it\nfor _ in it.count():\n    pass\n"),
    ("LOOP", "from itertools import cycle as spin\nfor _ in spin([1]):\n    pass\n"),
    ("LOOP", "from itertools import repeat\nfor _ in repeat(None):\n    pass\n"),
    ("LOOP", "from itertools import repeat\nfor _ in repeat(None, 10**15):\n    pass\n"),
    ("LOOP", "for _ in range(1_000 * 1_000_000):\n    pass\n"),
    ("LOOP", "for _ in iter(input, ''):\n    pass\n"),
    ("LOOP", "class A:\n    def __next__(self) -> int:\n        return 0\n"),
    ("LOOP", "def f(todo: list[int]) -> None:\n    for x in todo:\n        todo.append(x)\n"),
    ("LOOP", "def f(server: object) -> None:\n    server.serve_forever()\n"),
    ("RECUR", "def f(n: int) -> int:\n    return f(n - 1)\n"),
    ("RECUR", "def f() -> None:\n    g()\n\n\ndef g() -> None:\n    f()\n"),
    ("RECUR", "class A:\n    def f(self) -> None:\n        self.f()\n"),
    (
        "RECUR",
        "class A:\n    def f(self, loop: object) -> None:\n        loop.call_later(1, self.f)\n",
    ),
    ("RECUR", "class A:\n    def f(self, other: A) -> None:\n        other.f(self)\n"),
    ("RECUR", "def f(n: int) -> int:\n    return TABLE['f'](n)\n\n\nTABLE = {'f': f}\n"),
    (
        "RECUR",
        "TABLE = {'f': lambda n: TABLE['f'](n - 1)}\n\n\ndef f() -> None:\n    TABLE['f'](1)\n",
    ),
    ("RECUR", "def f() -> None:\n    def g() -> None:\n        g()\n\n    g()\n"),
]

GOOD = [
    'def f() -> None:\n    """Use # in a string."""\n    print("# not a comment")\n',
    "def f(poll: C) -> None:\n    for _ in range(9):\n        poll()\n    raise TimeoutError\n",
    "from itertools import repeat\nxs = list(zip(range(3), repeat(1, 3), strict=True))\n",
    "def total() -> int:\n    total = 0\n    return total\n",
    "x = 1\nx = x + 1\n",
    "class A:\n    def reset(self) -> None:\n        self.inner.reset()\n",
    "class A:\n    b: B\n    def f(self):\n        self.b.f()\n\n\nclass B:\n    def f(self): 0\n",
    "def f(xs: list[int], out: list[int]) -> None:\n    for x in xs:\n        out.append(x)\n",
]


def findings(root: Path, source: str) -> list[rules.Finding]:
    path = root / "packages/demo/src/pact/demo/example.py"
    path.parent.mkdir(parents=True)
    path.write_text(source, encoding="utf-8")
    return rules.check(root)[0]


@pytest.mark.parametrize(("rule", "source"), BAD)
def test_bad_code_is_reported(tmp_path: Path, rule: str, source: str) -> None:
    assert {finding.rule for finding in findings(tmp_path, source)} == {rule}


@pytest.mark.parametrize("source", GOOD)
def test_good_code_is_not_reported(tmp_path: Path, source: str) -> None:
    assert findings(tmp_path, source) == []


COPIED = """
    def first(values: list[float]) -> float:
        \"\"\"Add them up.\"\"\"
        total = 0.0
        for value in values:
            if value > 0.0:
                total = total + value * 2.0
        return total


    def second(numbers: list[float]) -> float:
        \"\"\"Say something else.\"\"\"
        answer = 0.0
        for number in numbers:
            if number > 0.0:
                answer = answer + number * {factor}
        return answer
"""


@pytest.mark.parametrize(("factor", "expected"), [("2.0", ["COPY"]), ("3.0", [])])
def test_a_renamed_copy_is_reported(tmp_path: Path, factor: str, expected: list[str]) -> None:
    source = dedent(COPIED).replace("{factor}", factor)
    assert [finding.rule for finding in findings(tmp_path, source)] == expected


def test_recursion_is_found_across_files(tmp_path: Path) -> None:
    folder = tmp_path / "packages/demo/src/pact/demo"
    folder.mkdir(parents=True)
    a = "from pact.demo import b\n\n\ndef f() -> None:\n    b.g()\n"
    b = "from pact.demo.a import f as other\n\n\ndef g() -> None:\n    other()\n"
    (folder / "a.py").write_text(a, encoding="utf-8")
    (folder / "b.py").write_text(b, encoding="utf-8")
    assert [finding.rule for finding in rules.check(tmp_path)[0]] == ["RECUR"]


@pytest.mark.parametrize(
    ("example", "expected"),
    [("careless", {"TEXT", "LOOP", "RECUR", "COPY"}), ("dodging", {"LOOP", "RECUR"})],
)
def test_whole_bad_modules_are_reported(tmp_path: Path, example: str, expected: set[str]) -> None:
    source = (EXAMPLES / f"{example}.txt").read_text(encoding="utf-8")
    assert {finding.rule for finding in findings(tmp_path, source)} == expected


def test_checking_nothing_is_an_error(tmp_path: Path) -> None:
    assert rules.main([str(tmp_path)]) == 2
