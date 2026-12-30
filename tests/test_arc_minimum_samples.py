import math

import numpy as np
import pytest

import phidl.path as pp
from phidl import Path


@pytest.mark.parametrize("angle", [-0.7, -0.2, 0.2, 0.7])
@pytest.mark.parametrize("radius", [1.0, 10.0])
def test_short_arc_keeps_endpoints(angle, radius):
    path = pp.arc(radius=radius, angle=angle)
    theta = math.radians(angle)
    end = [radius * math.sin(abs(theta)), math.copysign(radius * 2 * math.sin(theta / 2) ** 2, theta)]
    assert len(path.points) >= 2
    np.testing.assert_allclose(path.points[0], [0, 0], atol=1e-12)
    np.testing.assert_allclose(path.points[-1], end, atol=1e-12)
    assert path.length() > 0
    joined = Path().append(path).append(pp.straight(length=1))
    np.testing.assert_allclose(joined.points[-1], np.array(end) + [math.cos(theta), math.sin(theta)])


def test_zero_arc_is_no_op_when_appended():
    path = pp.arc(angle=0)
    assert path.length() == 0
    base = pp.straight(length=3)
    points = base.points.copy()
    base.append(path)
    np.testing.assert_array_equal(base.points, points)


def test_regular_sample_count_unchanged():
    assert len(pp.arc(angle=90, num_pts=720).points) == 180
