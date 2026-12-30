"""Integer coordinate arrays must not wrap in Port endpoint geometry."""

import math

import numpy as np
import pytest

from phidl import Device


@pytest.mark.parametrize(
    "dtype, endpoints",
    [
        (np.uint8, [(250, 240), (10, 20)]),
        (np.uint16, [(60000, 50000), (100, 200)]),
        (np.int8, [(-120, -100), (120, 100)]),
        (np.int16, [(30000, 30001), (32000, 32002)]),
        (np.int32, [(-2000000000, 2000000000), (2000000000, -2000000000)]),
        (np.float64, [(10.5, -3.25), (-2.5, 7.75)]),
    ],
)
def test_port_endpoints_numeric_coordinates(dtype, endpoints):
    port = Device().add_port(name="edge")
    supplied = np.array(endpoints, dtype=dtype)
    original = supplied.copy()
    # The geometric quantities are defined using real, not modular arithmetic.
    p1, p2 = [tuple(map(float, p)) for p in original]
    dx, dy = (p2[0] - p1[0], p2[1] - p1[1])
    port.endpoints = supplied
    np.testing.assert_allclose(port.midpoint, [(p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2])
    assert port.width == pytest.approx(math.hypot(dx, dy))
    assert port.orientation == pytest.approx(math.degrees(math.atan2(dx, -dy)))
    np.testing.assert_allclose(port.endpoints, original, atol=1e-6)
    np.testing.assert_array_equal(supplied, original)
