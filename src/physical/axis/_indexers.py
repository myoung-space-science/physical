import abc
import contextlib
import math
import numbers
import typing

import numpy.typing
import oprattr

from .. import abstract


T = typing.TypeVar('T')


I = typing.TypeVar('I', bound=typing.SupportsInt)


class Indexer(oprattr.Operand[T], abc.ABC):
    """A generalized axis-indexing type."""

    def __init__(self, data: T, floor: I|None, ceil: I|None):
        super().__init__(data)
        self._floor = floor
        self._ceil = ceil

    @abc.abstractmethod
    def shift(
        self, __x: I,
        floor: I|None=None,
        ceil: I|None=None,
    ) -> typing.Self:
        """Shift index value(s) by a given amount."""

    def __repr__(self):
        """Called for repr(self)."""
        return f"{self.__class__.__qualname__}({self})"

    @property
    def floor(self):
        return self._floor
    
    @property
    def ceil(self):
        return self._ceil


class Index(Indexer[int]):
    """An integral index value."""

    def __init__(self, data):
        super().__init__(data, 0, data)

    def __index__(self) -> int:
        """Called for lossless conversion to an integer."""
        return int(self)

    def __int__(self):
        """Called for int(self)."""
        return int(self._data)

    def __float__(self):
        """Called for float(self)."""
        return float(self._data)

    def __complex__(self):
        """Called for complex(self)."""
        return complex(self._data)

    def __round__(self, ndigits=None) -> typing.Self:
        """Called for round(self)."""
        return round(self._data, ndigits=ndigits)

    def __floor__(self) -> typing.Self:
        """Called for math.floor(self)."""
        return math.floor(self._data)

    def __ceil__(self) -> typing.Self:
        """Called for math.ceil(self)."""
        return math.ceil(self._data)

    def __trunc__(self) -> typing.Self:
        """Called for math.trunc(self)."""
        return math.trunc(self._data)

    def shift(self, __x: I, floor: I|None=None, ceil: I|None=None):
        index = int(self._data) + int(__x)
        f = self.floor if floor is None else floor
        c = self.ceil if ceil is None else ceil
        if f is not None and index < f:
            return index_factory(f)
        if index > c:
            return index_factory(c)
        return index_factory(index)

    def __str__(self):
        """Called for str(self)."""
        return str(self._data)


def index_factory(x, /):
    """Create a new axis index."""
    parsed = index_args(x)
    if isinstance(parsed, typing.SupportsInt):
        if isinstance(parsed, numpy.ndarray) and parsed.size == 1:
            return Index(int(parsed[0]))
        return Index(int(parsed))
    raise TypeError(
        f"Cannot convert {x} to a single integer"
    ) from None


class Indices(Indexer[numpy.typing.NDArray[numpy.integer]]):
    """A sequence of integral index values."""

    def __init__(self, data):
        super().__init__(data, None, data[-1])

    def shift(self, __x: I, floor: I|None=None, ceil: I|None=None):
        indices = numpy.array(self._data) + int(__x)
        f = self.floor if floor is None else floor
        c = self.ceil if ceil is None else ceil
        if f is not None:
            indices[indices < f] = f
        indices[indices > c] = c
        return indices_factory(indices)

    def __contains__(self, v):
        """Called for v in self."""
        return v in self._data

    def __iter__(self):
        """Called for iter(self)."""
        yield from self._data

    def __len__(self):
        """Called for len(self)."""
        return len(self._data)

    def __getitem__(self, i: typing.SupportsIndex, /):
        """Called for self[i]."""
        data = self._data[i]
        try:
            len(data)
        except TypeError:
            result = index_factory(data)
        else:
            result = indices_factory(data)
        return result

    def __str__(self):
        """Called for str(self)."""
        if len(self._data) <= 4:
            return f"[{', '.join(str(i) for i in self._data)}]"
        indices = [*self._data[:2], '...', *self._data[-2:]]
        return f"[{', '.join(str(i) for i in indices)}]"


def indices_factory(x, /):
    """Create a new sequence of axis indices."""
    parsed = indices_args(x)
    if all(isinstance(i, typing.SupportsInt) for i in parsed):
        return Indices(numpy.array(parsed, dtype=int))
    raise TypeError(
        f"The numerical values of {x} do not all support"
        " conversion to integral type"
    ) from None


def index_args(x, /):
    """Parse arguments to initialize `~Index`."""
    index = _index_args(x)
    if index is not None:
        return index
    indices = _indices_args(x)
    if indices is not None:
        return indices[0]
    raise TypeError(
        f"Cannot initialize {Index} from {x}"
        f", which has type {type(x)}"
    ) from None


def indices_args(x, /):
    """Parse arguments to initialize `~Indices`."""
    indices = _indices_args(x)
    if indices is not None:
        return indices
    index = _index_args(x)
    if index is not None:
        return [index]
    raise TypeError(
        f"Cannot initialize {Indices} from {x}"
        f", which has type {type(x)}"
    ) from None


def _index_args(x, /):
    """Helper for `index_args`."""
    if isinstance(x, numpy.ndarray) and x.dtype == int:
        if x.size == 1:
            v = x[0] if x.ndim == 1 else x
            return int(v)
        raise TypeError(
            f"Can only initialize {Index} from a"
            " zero- or one-dimensional array-like object"
        ) from None
    if isinstance(x, (numbers.Integral, numpy.integer)):
        return x
    if isinstance(x, (bytes, str)):
        try:
            index = int(x)
        except ValueError:
            return # Force a TypeError in factory
        return index
    if isinstance(x, abstract.Measurement):
        if x.isunitless:
            return x._data
        raise ValueError(
            f"Can only initialize {Index} from a unitless object"
        ) from None


def _indices_args(x, /):
    """Helper for `indices_args`."""
    if isinstance(x, range):
        return x
    if isinstance(x, (tuple, list)):
        if all(isinstance(i, str) for i in x):
            with contextlib.suppress(ValueError):
                return [int(i) for i in x]
        if all(isinstance(i, (numbers.Integral, numpy.integer)) for i in x):
            return x
    if isinstance(x, numpy.ndarray) and x.dtype == int:
        if x.size == 1:
            v = x[0] if x.ndim == 1 else x
            return numpy.array(int(v), ndmin=1)
        y = x.squeeze()
        ndim = y.ndim
        if ndim == 1:
            return y
        raise TypeError(
            f"Cannot initialize {Indices} from a {ndim}-D array"
        ) from None
    if isinstance(x, (numbers.Integral, numpy.integer)):
        return [x]
    if isinstance(x, Indices):
        return x._data
    if isinstance(x, abstract.Measurement):
        if x.isunitless:
            return _indices_args(x._data)
        raise ValueError(
            f"The argument to {Indices} must be unitless."
        ) from None

