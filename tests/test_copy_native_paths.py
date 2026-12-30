import gdspy
import numpy as np
import pytest

from phidl import Device
from phidl import geometry as pg


@pytest.mark.parametrize("kind", [gdspy.FlexPath, gdspy.RobustPath])
def test_copy_native_path(kind):
    if kind is gdspy.FlexPath:
        path = kind([(0, 0), (10, 0)], 2, layer=3, datatype=4)
    else:
        path = kind((0, 0), 2, layer=3, datatype=4)
        path.segment((10, 0))
    path.properties[1] = 'sample'
    source = Device()
    source.add(path)
    original = source.get_polygons(by_spec=True)[(3, 4)].copy()
    copied = pg.copy(source)
    assert len(copied.paths) == 1
    assert type(copied.paths[0]) is kind
    assert copied.paths[0] is not path
    assert copied.paths[0].properties == path.properties
    copied.paths[0].properties[1] = 'changed'
    assert path.properties[1] == 'sample'
    np.testing.assert_allclose(copied.get_polygons(by_spec=True)[(3, 4)], original)
    copied.paths[0].translate(20, -5)
    np.testing.assert_allclose(copied.get_polygons(by_spec=True)[(3, 4)], np.array(original) + [20, -5])
    np.testing.assert_allclose(source.get_polygons(by_spec=True)[(3, 4)], original)
