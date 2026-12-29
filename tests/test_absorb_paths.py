"""Device.absorb must preserve transformed path geometry exactly once."""

import gdspy
import numpy as np
import pytest
from phidl import Device
from phidl.device_layout import DeviceReference


@pytest.mark.parametrize("path_type", ["flex", "robust"])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("rotation", [0, 90, 180])
@pytest.mark.parametrize("reflection", [False, True])
def test_absorb_preserves_transformed_paths(path_type, nested, rotation, reflection):
    leaf = Device()
    leaf.add_polygon([(0, 0), (1, 0), (1, 1), (0, 1)], layer=(4, 2))
    if path_type == "flex":
        path = gdspy.FlexPath([(2, 3), (7, 3)], 2, layer=7, datatype=3)
    else:
        path = gdspy.RobustPath((2, 3), 2, layer=7, datatype=3)
        path.segment((7, 3))
    path.properties = {1: "path-property"}
    leaf.add(path)
    target = leaf
    if nested:
        target = Device()
        target.add(DeviceReference(leaf, origin=(3, 5)))
    top = Device()
    ref = DeviceReference(target, origin=(20, 30), rotation=rotation,
                          magnification=2, x_reflection=reflection)
    top.add(ref)
    before = top.get_polygons(by_spec=True)
    top.absorb(ref)
    assert ref not in top.references
    assert len(top.paths) == 1
    assert top.paths[0] is not path
    assert top.paths[0].properties == path.properties
    after = top.get_polygons(by_spec=True)
    assert after.keys() == before.keys()
    for spec in before:
        assert len(after[spec]) == len(before[spec])
        np.testing.assert_allclose(np.min(after[spec][0], axis=0),
                                   np.min(before[spec][0], axis=0), atol=1e-12)
        np.testing.assert_allclose(np.max(after[spec][0], axis=0),
                                   np.max(before[spec][0], axis=0), atol=1e-12)
    # The original child path remains at its original location.
    np.testing.assert_allclose(np.min(path.get_polygons()[0], axis=0), (2, 2), atol=1e-12)
    np.testing.assert_allclose(np.max(path.get_polygons()[0], axis=0), (7, 4), atol=1e-12)
