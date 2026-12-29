"""Layer filtering must select each GDS path exactly once."""

import gdspy
import numpy as np
import pytest

from phidl import Device


def make_device(path_type):
    leaf = Device()
    if path_type == "flex":
        p = gdspy.FlexPath([(0, 0), (10, 0)], [1, 2], offset=[-2, 3],
                           layer=[1, 2], datatype=[7, 8])
    else:
        p = gdspy.RobustPath((0, 0), [1, 2], offset=[-2, 3],
                             layer=[1, 2], datatype=[7, 8])
        p.segment((10, 0))
    p.properties = {7: "test-property"}
    leaf.add(p)
    parent = Device()
    parent.add_ref(leaf)
    return parent, leaf, p


@pytest.mark.parametrize("path_type", ["flex", "robust"])
@pytest.mark.parametrize("invert", [False, True])
@pytest.mark.parametrize("layers", [[], [(1, 7)], [(1, 7), (2, 8)], [(3, 9)]])
def test_path_layer_filter(path_type, invert, layers):
    parent, leaf, p = make_device(path_type)
    before = parent.get_polygons(by_spec=True)
    expected = {spec: polys for spec, polys in before.items()
                if (spec in layers) == invert}
    parent.remove_layers(layers=layers, invert_selection=invert)
    after = parent.get_polygons(by_spec=True)
    assert set(after) == set(expected)
    for spec in expected:
        assert len(after[spec]) == len(expected[spec])
        for actual, target in zip(after[spec], expected[spec]):
            np.testing.assert_allclose(actual, target, atol=1e-12)
    if len(expected) == 2:
        assert leaf.paths == [p]
    elif len(expected) == 1:
        assert len(leaf.polygons) == len(next(iter(expected.values())))
        assert all(poly.properties == p.properties for poly in leaf.polygons)
        assert not leaf.paths
    else:
        assert not leaf.paths
