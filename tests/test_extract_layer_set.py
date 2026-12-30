import numpy as np
import pytest

from phidl import Device
from phidl.geometry import extract


@pytest.mark.parametrize("layers", [{1, (2, 5)}, {(1, 0)}, {(2, 5)}, set()])
def test_extract_set_matches_list(layers):
    leaf = Device()
    leaf.add_polygon([(0, 0), (1, 0), (1, 1)], layer=(1, 0))
    leaf.add_polygon([(2, 0), (4, 0), (4, 1)], layer=(2, 5))
    leaf.add_polygon([(0, 2), (1, 2), (1, 3)], layer=(2, 6))
    root = Device()
    root.add_ref(leaf).move((8, 4))
    original = root.get_polygons(by_spec=True)
    result = extract(root, layers)
    control = extract(root, list(layers))
    assert result.get_polygons(by_spec=True).keys() == control.get_polygons(by_spec=True).keys()
    for layer, polygons in result.get_polygons(by_spec=True).items():
        np.testing.assert_array_equal(polygons, original[layer])
    assert len(root.references) == 1
    assert len(leaf.polygons) == 3
