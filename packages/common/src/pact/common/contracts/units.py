"""The unit of every number, as its type.

A type checker sees each unit as a type of its own: `Radians` can be added to `Radians`, but not
to `Degrees` or to a plain number. When the program runs, all of them are ordinary floats and
cost nothing. Write `Seconds(1.5)` to say what a number means, and `float(elapsed)` to leave the
units behind, for example in front of a formula that they cannot follow.
"""

from typing import TYPE_CHECKING, NewType, overload, override

type Unitless = float

if TYPE_CHECKING:
    from typing import Self

    class _Quantity:
        """A number that can be added to and compared with its own kind only."""

        def __init__(self, value: float, /) -> None: ...
        def __float__(self) -> float: ...
        def __hash__(self) -> int: ...
        def __neg__(self) -> Self: ...
        def __abs__(self) -> Self: ...
        def __add__(self, other: Self, /) -> Self: ...
        def __sub__(self, other: Self, /) -> Self: ...
        def __mod__(self, other: Self, /) -> Self: ...
        def __mul__(self, other: Unitless, /) -> Self: ...
        def __rmul__(self, other: Unitless, /) -> Self: ...
        @overload
        def __truediv__(self, other: Self, /) -> Unitless: ...
        @overload
        def __truediv__(self, other: Unitless, /) -> Self: ...
        def __lt__(self, other: Self, /) -> bool: ...
        def __le__(self, other: Self, /) -> bool: ...
        def __gt__(self, other: Self, /) -> bool: ...
        def __ge__(self, other: Self, /) -> bool: ...

    class Seconds(_Quantity):
        """How long something lasts, or when it happens on a given clock."""

    class Pixels(_Quantity):
        """How far apart two points of a camera image are, or where one lies."""

    class Degrees(_Quantity):
        """An angle as people and outside systems write it; compute with `Radians`."""

    class Radians(_Quantity):
        """An angle in the form that formulas expect; a full turn is two pi."""

        @override
        @overload
        def __truediv__(self, other: Self, /) -> Unitless: ...
        @overload
        def __truediv__(self, other: Unitless, /) -> Self: ...
        @overload
        def __truediv__(self, other: Seconds, /) -> "RadiansPerSecond": ...

    class RadiansPerSecond(_Quantity):
        """How fast an angle changes."""

        @override
        @overload
        def __mul__(self, other: Unitless, /) -> Self: ...
        @overload
        def __mul__(self, other: Seconds, /) -> Radians: ...
        @override
        @overload
        def __rmul__(self, other: Unitless, /) -> Self: ...
        @overload
        def __rmul__(self, other: Seconds, /) -> Radians: ...

    class Meters(_Quantity):
        """A distance, or a position along one axis."""

        @override
        @overload
        def __truediv__(self, other: Self, /) -> Unitless: ...
        @overload
        def __truediv__(self, other: Unitless, /) -> Self: ...
        @overload
        def __truediv__(self, other: Seconds, /) -> "MetersPerSecond": ...

    class MetersPerSecond(_Quantity):
        """How fast a position changes."""

        @override
        @overload
        def __mul__(self, other: Unitless, /) -> Self: ...
        @overload
        def __mul__(self, other: Seconds, /) -> Meters: ...
        @override
        @overload
        def __rmul__(self, other: Unitless, /) -> Self: ...
        @overload
        def __rmul__(self, other: Seconds, /) -> Meters: ...

    class Celsius(_Quantity):
        """How warm something is, or the difference between two temperatures."""

else:
    Seconds = NewType("Seconds", float)
    Pixels = NewType("Pixels", float)
    Degrees = NewType("Degrees", float)
    Radians = NewType("Radians", float)
    RadiansPerSecond = NewType("RadiansPerSecond", float)
    Meters = NewType("Meters", float)
    MetersPerSecond = NewType("MetersPerSecond", float)
    Celsius = NewType("Celsius", float)
