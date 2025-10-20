import typing

import metric
import numpy
import oprattr


class Unit(oprattr.mixins.Numpy):
    """A real-valued unit attribute."""

    def __init__(self, x: metric.Unit, /):
        self._x = x

    def __abs__(self):
        return self

    def __pos__(self):
        return self

    def __neg__(self):
        return self

    def __eq__(self, other):
        return binary(oprattr.operators.eq, self, other)

    def __ne__(self, other):
        return not (self == other)

    def __mul__(self, other):
        return binary(oprattr.operators.mul, self, other)

    def __rmul__(self, other):
        return binary(oprattr.operators.mul, other, self)

    def __truediv__(self, other):
        return binary(oprattr.operators.truediv, self, other)

    def __rtruediv__(self, other):
        return binary(oprattr.operators.truediv, other, self)

    def __floordiv__(self, other):
        return binary(oprattr.operators.truediv, self, other)

    def __rfloordiv__(self, other):
        return binary(oprattr.operators.truediv, other, self)

    def __mod__(self, other):
        return binary(oprattr.operators.truediv, self, other)

    def __rmod__(self, other):
        return binary(oprattr.operators.truediv, other, self)

    def __pow__(self, other):
        return binary(oprattr.operators.pow, self, other)

    def __rpow__(self, other):
        return binary(oprattr.operators.pow, other, self)

    def __repr__(self):
        """Called for repr(self)."""
        return f"{self.__class__.__qualname__}({self})"

    def __str__(self):
        """Called for str(self)."""
        return str(self._x)


@Unit.implementation(numpy.sqrt)
def numpy_sqrt(x: Unit):
    """Called for numpy.sqrt(x)."""
    return x ** 0.5


def binary(f: typing.Callable, a, b):
    """Compute the binary operation f(a, b)."""
    if isinstance(a, Unit) and isinstance(b, Unit):
        return f(a._x, b._x)
    if isinstance(a, Unit):
        return f(a._x, b)
    if isinstance(b, Unit):
        return f(a, b._x)
    return f(a, b)


def factory(x: metric.UnitLike, /):
    """Create a unit attribute from `x`."""
    return Unit(metric.unit(x))

