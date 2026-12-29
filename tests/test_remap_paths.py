"""Layer remapping preserves native path tracks and geometry."""
import gdspy
import numpy as np
import pytest
from phidl import Device


@pytest.mark.parametrize("kind", ["flex", "robust"])
@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("mapping", [
    {(1, 4): (9, 8)}, {(1, 4): (2, 5), (2, 5): (1, 4)},
    {(1, 4): (2, 5)}, {(4, 8): (7, 2)}
])
def test_remap_native_path_tracks(kind, cached, nested, mapping):
    child = Device()
    if kind == "flex":
        path = gdspy.FlexPath([(0, 0), (10, 0)], [1, 2], offset=4,
                              layer=[1, 2], datatype=[4, 5])
    else:
        path = gdspy.RobustPath((0, 0), [1, 2], offset=4,
                                layer=[1, 2], datatype=[4, 5])
        path.segment((10, 0))
    path.properties = {7: "test"}
    child.add(path)
    top = child
    if nested:
        top = Device()
        top.add_ref(child).move((3, 4))
        top.add_ref(child).move((20, 15))
    if cached:
        top.get_polygons(by_spec=True)
    specs = [(1, 4), (2, 5)]
    expected = [mapping.get(spec, spec) for spec in specs]
    top.remap_layers(mapping)
    assert list(zip(path.layers, path.datatypes)) == expected
    assert child.paths[0] is path
    assert path.properties == {7: "test"}
    polygons = top.get_polygons(by_spec=True)
    assert set(polygons) == set(expected)
    for spec in set(expected):
        counts = expected.count(spec) * (2 if nested else 1)
        assert len(polygons[spec]) == counts
    assert np.isclose(sum(gdspy.Polygon(p).area() for ps in polygons.values() for p in ps),
                      30 * (2 if nested else 1))
