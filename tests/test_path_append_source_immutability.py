import numpy as np
import pytest

import phidl.path as pp
from phidl import Path


@pytest.mark.parametrize("read_only", [False, True])
@pytest.mark.parametrize("use_path", [False, True])
@pytest.mark.parametrize("angle", [0, 31])
def test_append_does_not_change_source(read_only, use_path, angle):
    values = np.array([[2.0, 3.0], [4.0, 3.0], [7.0, 5.0]])
    if use_path:
        segment = Path(values)
        values = segment.points
    else:
        segment = values
    if read_only:
        values.flags.writeable = False
    original = values.copy()
    path = pp.straight(length=10).rotate(angle).move((4, -2))
    destination = path.points[-1].copy()
    radians = np.deg2rad(angle)
    R = np.array(
        [[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]]
    )
    expected = (original - original[0]) @ R.T + destination
    path.append(segment)
    np.testing.assert_allclose(path.points[-len(values) :], expected)
    np.testing.assert_array_equal(values, original)
    for i in range(3):
        new_path = Path()
        new_path.append(segment)
        np.testing.assert_allclose(new_path.points, original - original[0])
        np.testing.assert_array_equal(values, original)
