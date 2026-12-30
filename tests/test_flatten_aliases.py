import numpy as np
import pytest

from phidl import Device


@pytest.mark.parametrize("layer", [None, 7, (8, 3)])
def test_flatten_invalidates_replaced_element_aliases(layer):
    child = Device("child")
    child.add_polygon([(0, 0), (3, 0), (3, 2), (0, 2)], layer=2)
    parent = Device("parent")
    parent.add_ref(child, alias="ref").move((10, 0))
    parent.add_array(child, columns=2, rows=1, spacing=(4, 4), alias="array")
    parent["poly"] = parent.add_polygon([(0, 10), (1, 10), (1, 11)], layer=3)
    parent.add_port("in", midpoint=(0, 0), width=1, orientation=0)
    bounds = parent.bbox.copy()
    area = parent.area()

    assert set(parent.aliases) == {"ref", "array", "poly"}
    assert parent.flatten(single_layer=layer) is parent
    assert parent.references == []
    assert parent.aliases == {}
    for key in ("ref", "array", "poly"):
        with pytest.raises(ValueError, match="does not exist"):
            parent[key]
    assert parent.area() == pytest.approx(area)
    np.testing.assert_allclose(parent.bbox, bounds)
    assert set(parent.ports) == {"in"}
    assert len(child.polygons) == 1


def test_flatten_new_alias_can_be_reused_afterward():
    device = Device("device")
    polygon = device.add_polygon([(0, 0), (2, 0), (2, 1)])
    device["poly"] = polygon
    device.flatten()
    replacement = Device("replacement")
    alias = device.add_ref(replacement, alias="poly")
    assert device["poly"] is alias
    assert alias in device.references
