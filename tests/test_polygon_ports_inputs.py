"""Regression tests for portable, reusable polygon vertex sequences."""
import numpy as np
import pytest

from phidl import geometry as pg


@pytest.mark.parametrize("container", [list, tuple, np.array])
def test_polygon_ports_does_not_mutate_and_supports_array_like(container):
    x = container([0, 4, 3, 0])
    y = container([0, 0, 2, 2])
    before_x, before_y = list(x), list(y)
    for _ in range(3):
        d = pg.polygon_ports(x, y)
        assert list(d.ports) == ["1", "2", "3", "4"]
        np.testing.assert_allclose(d.ports["1"].midpoint, [2, 0])
        np.testing.assert_allclose(d.ports["1"].width, 4)
        np.testing.assert_allclose(d.ports["1"].normal[1] - d.ports["1"].normal[0], [0, -1], atol=1e-12)
        assert list(x) == before_x and list(y) == before_y


def test_default_polygon_ports_is_repeatable():
    for _ in range(5):
        d = pg.polygon_ports()
        assert len(d.ports) == 4
        np.testing.assert_allclose([p.width for p in d.ports.values()], np.ones(4))
