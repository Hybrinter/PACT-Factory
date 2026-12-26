"""Docstrings must be complete and numbers must have units; good code is left alone."""

import re
import subprocess
from pathlib import Path

import pytest

from codecheck import specs

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = Path(__file__).parent / "examples"


def findings(root: Path, source: str, name: str = "example.py") -> list[specs.Finding]:
    """Check one source file."""
    path = root / "packages/demo/src/pact/demo" / name
    path.parent.mkdir(parents=True)
    path.write_text(source, encoding="utf-8")
    return specs.check(root)[0]


def document(signature: str, doc: str, body: str = "...") -> str:
    """Write a function from its parts."""
    return f'def {signature}:\n    """{doc}\n    """\n    {body}\n'


ARGS = "\n\n    Args:\n        angle: Where to point, seen from the boresight."
RETURNS = "\n\n    Returns:\n        Whether the mechanism arrived before the deadline."
TURN = "turn(angle: Radians) -> bool"
SUMMARY = "Move the camera smoothly."

INCOMPLETE = [
    ("has no docstring", "def turn() -> None: ...\n"),
    ("has no docstring", "class Turn: ...\n"),
    ("only repeats its name", document("turn() -> None", "Turn the turn.")),
    ("only repeats its name", 'class TrackerManager:\n    """Manager for the tracker."""\n'),
    ("exactly `angle`", document(TURN, SUMMARY + RETURNS)),
    (
        "exactly `b`, `a`, in this order",
        document(
            "turn(b: int, *, a: int) -> None",
            f"{SUMMARY}\n\n    Args:\n        a: First axis.\n        b: Second axis.",
        ),
    ),
    ("nothing to list", document("turn() -> None", SUMMARY + ARGS)),
    (
        "the description of `angle`",
        document("turn(angle: int) -> None", f"{SUMMARY}\n\n    Args:\n        angle: The angle."),
    ),
    ("needs a `Returns:` section", document(TURN, SUMMARY + ARGS)),
    (
        "adds nothing",
        document("turn() -> int", f"{SUMMARY}\n\n    Returns:\n        The turned value."),
    ),
    ("needs a `Yields:` section", document("turn() -> Iterator[int]", SUMMARY, "yield 1")),
    ("raises `ValueError`", document("turn() -> None", SUMMARY, "raise ValueError('no')")),
    (
        "`Attributes:` of `Pose` must describe exactly `x`, `y`",
        f'@dataclass(frozen=True)\nclass Pose:\n    """{SUMMARY}"""\n\n    x: int\n    y: int\n',
    ),
    (
        "`Attributes:` of `Pose` must describe exactly `x`",
        f'class Pose(NamedTuple):\n    """{SUMMARY}"""\n\n    x: int\n',
    ),
    (
        "has no docstring",
        f'class Sensor(Protocol):\n    """{SUMMARY}"""\n\n    def read(self) -> int: ...\n',
    ),
]

STAND_INS = [
    "return table.get('angle', 0)",
    "return table.get('angle', FALLBACK)",
    "return getattr(table, 'angle', 0)",
    "return next(iter(table), 0)",
    "with contextlib.suppress(OSError):\n        load()",
    "try:\n        load()\n    except OSError:\n        return",
]

BARE = [
    "def _f(x: float) -> None: ...\n",
    "def _f() -> float: ...\n",
    "def _f(*xs: float) -> None: ...\n",
    "def _f(table: dict[str, list[float]]) -> None: ...\n",
    "def _f(done: Callable[[float], None]) -> None: ...\n",
    "def _f() -> None:\n    def g(x: float | None) -> None: ...\n",
    "class _A:\n    x: float\n",
    "_x: float = 1.0\n",
    "type _Angle = float\n",
    "_Angle = float\n",
    "_Vector = tuple[float, float]\n",
    "_Angle = NewType('_Angle', float)\n",
    "def _f[T: float](x: T) -> T: ...\n",
    "def _f(x: np.float64) -> None: ...\n",
    "def _f(x: complex) -> None: ...\n",
]

COMPLETE = f'''
@dataclass(frozen=True)
class Pose:
    """{SUMMARY}

    Attributes:
        angle: Where the camera points, seen from the
            boresight: positive is up.
        covariance: Uncertainty of angle and rate [rad, rad/s].
    """

    angle: Radians
    covariance: NDArray[np.float64]
    count: ClassVar[int] = 0
    _cache: int = 0

    def __post_init__(self) -> None:
        """Refuse poses outside the mechanism's travel.

        Raises:
            pact.demo.TravelError: If the angle cannot be reached.
        """
        if self.angle > LIMIT:
            raise TravelError

    @property
    def rate(self) -> Radians:
        """How fast the camera moves right now."""
        return Radians(float(self.angle))

    @override
    def __repr__(self) -> str:
        return "Pose"

    def turn(self, angle: Radians, *others: Radians, **options: int) -> bool:
        """{SUMMARY}

        It takes a while: see the manual.

        Args:
            angle: Where to point.
            *others: Further stops on the way.
            **options: Settings (see the manual).

        Returns:
            True if every stop was reached: otherwise False.

        Raises:
            OSError: If the motor does not answer.

        Defaults:
            A missing setting becomes 0, which the log records.
        """
        try:
            return move(options.get("speed", 0))
        except OSError as error:
            log(error)
            raise


def _helper(table: dict[str, int]) -> int | None:
    return table.get("angle", None)


def _parse(texts: list[str]) -> list[Seconds]:
    return [Seconds(x) for x in map(float, texts) if isinstance(x, float)]
'''


@pytest.mark.parametrize(("message", "source"), INCOMPLETE)
def test_an_incomplete_docstring_is_reported(tmp_path: Path, message: str, source: str) -> None:
    found = findings(tmp_path, source)
    assert [(f.rule, message in f.message) for f in found] == [("SPEC", True)]


@pytest.mark.parametrize("name", ["f", "_f"])
@pytest.mark.parametrize("body", STAND_INS)
def test_a_silent_stand_in_is_reported(tmp_path: Path, name: str, body: str) -> None:
    source = document(f"{name}() -> None", SUMMARY, body)
    assert ["`Defaults:`" in f.message for f in findings(tmp_path, source)] == [True]


@pytest.mark.parametrize("source", BARE)
def test_a_number_without_a_unit_is_reported(tmp_path: Path, source: str) -> None:
    assert {f.rule for f in findings(tmp_path, source)} == {"UNIT"}


def test_good_code_is_not_reported(tmp_path: Path) -> None:
    assert findings(tmp_path, COMPLETE) == []


def test_the_units_themselves_may_use_bare_numbers(tmp_path: Path) -> None:
    assert findings(tmp_path, "type Unitless = float\n", "units.py") == []


def test_checking_nothing_is_an_error(tmp_path: Path) -> None:
    assert specs.main([str(tmp_path)]) == 2


def test_the_type_checker_keeps_units_apart(tmp_path: Path) -> None:
    source = (EXAMPLES / "units.txt").read_text(encoding="utf-8")
    path = tmp_path / "example.py"
    path.write_text(source, encoding="utf-8")
    settings = str(ROOT / "pyproject.toml")
    done = subprocess.run(
        ["pyrefly", "check", "--output-format", "min-text", "--config", settings, str(path)],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    wrong = {n for n, line in enumerate(source.splitlines(), 1) if line.endswith("# wrong")}
    reported = re.findall(r"^\s*ERROR .*?example\.py:(\d+):", done.stdout, re.MULTILINE)
    assert {int(line) for line in reported} == wrong, done.stdout


def test_an_unfinished_function_needs_all_but_the_error(tmp_path: Path) -> None:
    whole = document(TURN, SUMMARY + ARGS + RETURNS, "raise NotImplementedError")
    assert findings(tmp_path / "a", whole) == []
    rules = {
        f.rule
        for f in findings(tmp_path / "b", document(TURN, SUMMARY, "raise NotImplementedError"))
    }
    assert rules == {"SPEC"}


@pytest.mark.parametrize(
    "body",
    [
        "raise NotImplementedError('later')",
        "print(1)\n    raise NotImplementedError",
        "if angle:\n        raise NotImplementedError",
        "try:\n        print(1)\n    except NotImplementedError:\n        raise",
        "raise builtins.NotImplementedError",
        "raise NotImplementedError from None",
    ],
)
def test_a_function_is_either_unfinished_or_not(tmp_path: Path, body: str) -> None:
    source = document("_turn(angle: int) -> None", SUMMARY, body)
    assert [finding.rule for finding in findings(tmp_path, source)] == ["STUB"]


def test_the_error_cannot_hide_behind_another_name(tmp_path: Path) -> None:
    assert [f.rule for f in findings(tmp_path, "Later = NotImplementedError\n")] == ["STUB"]
