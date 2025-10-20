import numpy
import pytest

import metric
import physical


def test_operations():
    """Test numeric operations on units."""
    meter = physical.unit('meter')
    msqr = meter ** 2
    assert isinstance(msqr, metric.Unit)
    assert msqr == meter * meter
    assert msqr == 'm^2'
    assert numpy.sqrt(meter) == meter ** 0.5
    joule = physical.unit('joule')
    assert isinstance(meter / joule, metric.Unit)
    with pytest.raises(ValueError):
        2 * meter
    with pytest.raises(TypeError):
        meter + meter

