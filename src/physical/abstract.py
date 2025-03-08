import abc
import typing

import metric
import numpy.typing
import oprattr


T = typing.TypeVar('T')


@typing.runtime_checkable
class Value(oprattr.abstract.Real, typing.Protocol):
    """Abstract protocol for singular real-valued objects."""

    __slots__ = ()

    @abc.abstractmethod
    def __int__(self) -> int:
        """Called for int(self)."""

    @abc.abstractmethod
    def __float__(self) -> float:
        """Called for float(self)."""

    @abc.abstractmethod
    def __complex__(self) -> complex:
        """Called for complex(self)."""

    @abc.abstractmethod
    def __round__(self) -> typing.Self:
        """Called for round(self)."""

    @abc.abstractmethod
    def __floor__(self) -> typing.Self:
        """Called for math.floor(self)."""

    @abc.abstractmethod
    def __ceil__(self) -> typing.Self:
        """Called for math.ceil(self)."""

    @abc.abstractmethod
    def __trunc__(self) -> typing.Self:
        """Called for math.trunc(self)."""


@typing.runtime_checkable
class Sequence(oprattr.abstract.Real, typing.Protocol):
    """Abstract protocol for real-valued array-like objects."""

    __slots__ = ()

    @abc.abstractmethod
    def __contains__(self, v, /) -> bool:
        """Called for v in self."""

    @abc.abstractmethod
    def __len__(self) -> int:
        """Called for len(self)."""

    @abc.abstractmethod
    def __iter__(self):
        """Called for iter(self)."""

    @abc.abstractmethod
    def __getitem__(self, i, /) -> typing.Self:
        """Called for self[i]."""

    @abc.abstractmethod
    def __array__(self, *args, **kwargs) -> numpy.typing.NDArray:
        """Called for numpy.array(self, ...)."""


@typing.runtime_checkable
class Object(oprattr.abstract.Real, typing.Protocol[T]):
    """The fundamental physical object."""

    def __init__(self, data: T) -> None:
        self._data = data


@typing.runtime_checkable
class Measurement(Object[T], typing.Protocol):
    """A physical object with a metric unit."""

    def __init__(self, data: T, unit: str|metric.Unit):
        super().__init__(data)
        self._unit = unit

    @property
    def isunitless(self) -> bool:
        """True if this object's unit is '1'."""
        return self.unit == '1'

    @property
    def unit(self) -> metric.Unit:
        """The metric unit of this object's data."""
        return self._unit

    @abc.abstractmethod
    def withunit(self, unit: str|metric.Unit) -> typing.Self:
        """Convert this object to the new unit."""
        raise NotImplementedError

