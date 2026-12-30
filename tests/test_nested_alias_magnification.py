import math

import numpy as np
import pytest

from phidl import Device
from phidl.device_layout import DeviceReference


def transform(points, scale, rotation, reflected, origin):
    """Independent Cartesian transformation of a point collection."""
    points = np.array(points, dtype=float) * (1 if scale is None else scale)
    if reflected:
        points[:, 1] *= -1
    theta = math.radians(0 if rotation is None else rotation)
    c, s = math.cos(theta), math.sin(theta)
    return np.column_stack((points[:, 0] * c - points[:, 1] * s,
                            points[:, 0] * s + points[:, 1] * c)) + origin


@pytest.mark.parametrize("outer_scale", [0.5, 2, None])
@pytest.mark.parametrize("inner_scale", [None, 1.5])
@pytest.mark.parametrize("outer_reflected", [False, True])
@pytest.mark.parametrize("inner_reflected", [False, True])
def test_nested_alias_geometry(outer_scale, inner_scale, outer_reflected, inner_reflected):
    vertices = [(1, 2), (3, 2), (2, 4)]
    leaf = Device("leaf")
    leaf.add_polygon(vertices, layer=(4, 7))
    middle = Device("middle")
    inner = middle.add_ref(leaf, alias="child")
    inner.origin = (7, -2)
    inner.rotation = 35
    inner.magnification = inner_scale
    inner.x_reflection = inner_reflected
    outer = DeviceReference(middle, origin=(11, -4), rotation=-20,
                            magnification=outer_scale, x_reflection=outer_reflected)
    alias = outer["child"]
    expected = transform(
        transform(vertices, inner_scale, 35, inner_reflected, (7, -2)),
        outer_scale, -20, outer_reflected, (11, -4)
    )
    np.testing.assert_allclose(alias.get_polygons()[0], expected, atol=1e-12)
    np.testing.assert_allclose(alias.get_polygons()[0], outer.get_polygons()[0], atol=1e-12)
    assert inner.magnification == inner_scale
    assert inner.rotation == 35
    assert tuple(inner.origin) == (7, -2)
    assert alias.parent is leaf


def test_nested_alias_implicit_rotation():
    leaf = Device("leaf")
    leaf.add_polygon([(1, 2), (3, 2), (2, 4)])
    middle = Device("middle")
    inner = middle.add_ref(leaf, alias="child")
    inner.rotation = None
    outer = DeviceReference(middle, rotation=37, magnification=2, x_reflection=True)
    np.testing.assert_allclose(outer["child"].get_polygons()[0],
                               outer.get_polygons()[0], atol=1e-12)
