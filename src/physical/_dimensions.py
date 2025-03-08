import collections.abc
import numbers
import operator
import typing

import nonstring


class Dimensions(collections.abc.Sequence):
    """A representation of one or more array-axis names.

    This class is formally a sequence but it supports certain set-like
    operations in an order-preserving way.
    """

    def __init__(self, names: typing.Tuple[str]) -> None:
        self._names = names

    def __eq__(self, other) -> bool:
        """Called for self == other."""
        if isinstance(other, Dimensions):
            return self._names == other._names
        if isinstance(other, str) and len(self) == 1:
            return self._names[0] == other
        try:
            truth = self._names == tuple(other)
        except TypeError:
            return False
        return truth

    def __lt__(self, other) -> bool:
        """Called for self < other."""
        return comparison(self, other, operator.lt)

    def __le__(self, other) -> bool:
        """Called for self <= other."""
        return comparison(self, other, operator.le)

    def __gt__(self, other) -> bool:
        """Called for self > other."""
        return comparison(self, other, operator.gt)

    def __ge__(self, other) -> bool:
        """Called for self >= other."""
        return comparison(self, other, operator.ge)

    def replace(self, old: str, new: str) -> typing.Self:
        """Replace a single dimension."""
        return factory(*[new if n == old else n for n in self._names])

    def insert(
        self,
        name: str,
        index: typing.SupportsIndex=None,
    ) -> typing.Self:
        """Insert the named dimension at `index`."""
        names = list(self._names)
        if index is not None:
            names.insert(index, name)
        else:
            names.append(name)
        return factory(*names)

    def __and__(self, other) -> typing.Self:
        """Called for self & other."""
        try:
            those = _get_dimensions_operand(other)
        except DimensionTypeError:
            return NotImplemented
        full = list(self._names) + those
        common = set(self._names) & set(those)
        return factory(*[n for n in full if n in common])

    def __rand__(self, other) -> typing.Self:
        """Called for other & self."""
        try:
            those = _get_dimensions_operand(other)
        except DimensionTypeError:
            return NotImplemented
        full = those + list(self._names)
        common = set(self._names) & set(those)
        return factory(*[n for n in full if n in common])

    def __sub__(self, other) -> typing.Self:
        """Called for self - other."""
        try:
            those = _get_dimensions_operand(other)
        except DimensionTypeError:
            return NotImplemented
        return factory(*[n for n in self if n not in those])

    def __rsub__(self, other) -> typing.Self:
        """Called for other - self."""
        if isinstance(other, Dimensions):
            return factory(*[n for n in other if n not in self])
        raise NotImplemented

    def __or__(self, other) -> typing.Self:
        """Called for self | other."""
        try:
            those = _get_dimensions_operand(other)
        except DimensionTypeError:
            return NotImplemented
        these = list(self._names)
        try:
            merged = nonstring.merge(these, those)
        except nonstring.MergeError as err:
            errmsg = str(err).replace('entries', 'dimensions')
            raise ValueError(errmsg) from err
        return factory(merged)

    def __ror__(self, other) -> typing.Self:
        """Called for other | self."""
        try:
            those = _get_dimensions_operand(other)
        except DimensionTypeError:
            return NotImplemented
        these = list(self._names)
        try:
            merged = nonstring.merge(those, these)
        except nonstring.MergeError as err:
            errmsg = str(err).replace('entries', 'dimensions')
            raise ValueError(errmsg) from err
        return factory(merged)

    def __xor__(self, other) -> typing.Self:
        """Called for self ^ other."""
        try:
            those = _get_dimensions_operand(other)
        except DimensionTypeError:
            return NotImplemented
        return (self - those) | (those - self)

    def __rxor__(self, other) -> typing.Self:
        """Called for other ^ self."""
        try:
            those = _get_dimensions_operand(other)
        except DimensionTypeError:
            return NotImplemented
        return (those - self) | (self - those)

    def copy(self) -> typing.Self:
        """Create a copy of this instance."""
        return factory(*self._names)

    @typing.overload
    def dimensions_permute(
        self: typing.Self,
        order: typing.Iterable[typing.SupportsIndex],
    ) -> typing.Self: ...

    @typing.overload
    def dimensions_permute(
        self: typing.Self,
        *order: typing.SupportsIndex,
    ) -> typing.Self: ...

    def permute(self, *args, **kwargs) -> typing.Self:
        """Reorder these dimensions."""
        if args and 'order' in kwargs:
            raise TypeError("Too many arguments") from None
        if args:
            if len(args) == 1:
                return _permute(self, args[0])
            return _permute(self, args)
        if 'order' in kwargs:
            return _permute(self, kwargs['order'])
        raise TypeError("No arguments") from None

    def mismatch(self, other: typing.Iterable[str]):
        """Raise an exception if `self < other` or `self > other`.

        This is a convenience method to checking whether `self == other` in a
        set-wise sense, and issuing a descriptive error message when `self !=
        other`, depending upon whether `self` is a subset of `other` or vice
        versa.
        
        This instance method can also be used as a static method to compare two
        iterables of strings.

        Parameters
        ----------
        self : dimensions or iterable of strings
            The reference set of named dimensions
        other : iterable of strings
            The object to compare to this collection (or to the first argument,
            when called as a static method).

        Returns
        -------
        `None`
            The two collections are equal in a set-wise sense.

        Raises
        ------
        `ValueError`
            The two collections are unequal in a set-wise sense.

        """
        x = set(self)
        y = set(other)
        if x < y:
            raise ValueError("Not enough dimensions") from None
        if x > y:
            diff = x - y
            dims = nonstring.join(diff, 'or', quoted=True)
            raise ValueError(
                f"Original dimensions do not include {dims}"
            ) from None

    def __hash__(self) -> int:
        """Support use as a mapping key."""
        return hash(self._names)

    def __len__(self) -> int:
        """Called for len(self)."""
        return len(self._names)

    def __getitem__(self, i: typing.SupportsIndex, /) -> str:
        """Called for self[i]."""
        return self._names[i]

    def __repr__(self):
        """Called for repr(self)."""
        return f"{self.__class__.__qualname__}({self})"

    def __str__(self):
        """Called for str(self)."""
        return f"{{{', '.join(repr(name) for name in self._names)}}}"


T = typing.TypeVar('T')


class DimensionTypeError(Exception):
    """Invalid type for operation on dimensions."""


def comparison(a: Dimensions, b, f: typing.Callable[..., T]) -> T:
    """Implement a binary comparison between `a` and `b`."""
    these = set(a._names)
    those = set(b._names if isinstance(b, Dimensions) else b)
    return f(these, those)


def _get_dimensions_operand(arg) -> typing.List[str]:
    """Return an appropriate operand for binary operations."""
    if isinstance(arg, Dimensions):
        return list(arg._names)
    if isinstance(arg, str):
        return [arg]
    try:
        iter(arg)
    except TypeError:
        raise DimensionTypeError(arg)
    if all(isinstance(i, str) for i in arg):
        return list(arg)
    raise DimensionTypeError(arg)


def _permute(
    a: Dimensions,
    axes: typing.Iterable[typing.SupportsIndex],
) -> Dimensions:
    """Helper for `~permute`."""
    try:
        names = [a[axis] for axis in axes]
    except (IndexError, TypeError) as err:
        raise ValueError(
            "Cannot interpret all values as indices"
        ) from err
    a.mismatch(names)
    return factory(names)


def factory(*args):
    """Create a new set of data dimensions."""
    return Dimensions(parse_args(*args))


def parse_args(*args):
    """Parse arguments to initialize an instance of `Dimensions`."""
    if len(args) == 1:
        arg = args[0]
        if isinstance(arg, numbers.Real):
            return tuple(f'x{i}' for i in range(arg))
    unwrapped = nonstring.unwrap(args, newtype=tuple)
    unique = nonstring.unique(unwrapped, separable=True)
    return _compute_names(unique)


def _compute_names(args: typing.Iterable[str]) -> typing.Tuple[str]:
    """Determine the instance names from arguments."""
    if isinstance(args, Dimensions):
        return args._names
    if all(isinstance(arg, str) for arg in args):
        return tuple(args)
    raise TypeError(
        f"Unable to compute dimension names from {args!r}"
    ) from None

