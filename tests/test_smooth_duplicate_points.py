"""Repeated waypoints must not introduce a zero-length segment."""
import numpy as np
import pytest

import phidl.path as pp


@pytest.mark.parametrize("corner", [pp.arc, pp.euler])
@pytest.mark.parametrize("counts", [(2, 1, 1), (1, 3, 1), (1, 1, 2), (2, 3, 2)])
def test_repeated_waypoints(corner, counts):
    points = np.array([[3.0, 4.0], [13.0, 4.0], [13.0, 14.0]])
    repeated = np.repeat(points, counts, axis=0)
    original = repeated.copy()
    with np.errstate(divide="raise", invalid="raise"):
        actual = pp.smooth(repeated, radius=2, corner_fun=corner)
        expected = pp.smooth(points, radius=2, corner_fun=corner)
    np.testing.assert_array_equal(repeated, original)
    np.testing.assert_array_equal(actual.points, expected.points)
    assert actual.start_angle == expected.start_angle
    assert actual.end_angle == expected.end_angle


@pytest.mark.parametrize("points", [[(1, 2)], [(1, 2), (1, 2)], [(1, 2)] * 4])
def test_no_nonzero_segment(points):
    with pytest.raises(ValueError, match="distinct consecutive"):
        pp.smooth(points)


def test_real_doubleback_still_rejected():
    with pytest.raises(ValueError, match="double-back"):
        pp.smooth([(0, 0), (20, 0), (20, 0), (0, 0)])
