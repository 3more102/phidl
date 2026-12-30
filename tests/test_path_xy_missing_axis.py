import numpy as np
import pytest
from phidl import Device
from phidl.routing import path_xy


@pytest.mark.parametrize("start,end,directions", [
    ((0, 0), (4, 2), "x"),
    ((0, 0), (4, 2), "yy"),
    ((2, -3), (-4, -3), "Y"),
    ((-1, 2), (-1, -8), "XX"),
    ((0, 0), (2, 3), ""),
])
@pytest.mark.parametrize("use_ports", [False, True])
def test_missing_axis_is_rejected(start, end, directions, use_ports):
    if use_ports:
        d = Device()
        start = d.add_port("start", midpoint=start)
        end = d.add_port("end", midpoint=end)
    with pytest.raises(ValueError, match="directions"):
        path_xy(start, end, directions)


@pytest.mark.parametrize("end,directions", [
    ((4, 2), "xy"), ((4, 2), "xxyx"), ((4, 0), "XX"),
    ((0, -3), "Y"), ((-4, 2), "yx"), ((0, 2), "xy"),
])
def test_valid_route_keeps_endpoint_and_manhattan_segments(end, directions):
    path = path_xy((0, 0), end, directions)
    np.testing.assert_allclose(path.points[-1], end)
    delta = np.diff(path.points, axis=0)
    assert np.all(np.count_nonzero(delta, axis=1) == 1)
