import numpy as np
import pytest

from phidl import Device
from phidl import geometry as pg


@pytest.mark.parametrize('destination', [7, (8, 13), None])
def test_flatten_layer_argument(destination):
    leaf = pg.rectangle((3, 4), layer=(2, 6))
    leaf.add_label('leaf', position=(1, 1), layer=(5, 1))
    top = Device()
    top.add_polygon([(0, 0), (1, 0), (1, 1)], layer=(4, 9))
    top.add_ref(leaf).move((10, 20))
    expected = pg.copy(top).flatten(single_layer=destination)
    original = top.get_polygons(by_spec=True)
    result = pg.flatten(top, single_layer=destination)
    assert result.references == []
    assert result is not top and len(top.references) == 1
    assert set(result.get_polygons(by_spec=True)) == set(expected.get_polygons(by_spec=True))
    for spec, polys in expected.get_polygons(by_spec=True).items():
        got = result.get_polygons(by_spec=True)[spec]
        assert len(got) == len(polys)
        for index, polygon in enumerate(polys):
            np.testing.assert_array_equal(polygon, got[index])
    assert [(l.text, l.layer, l.texttype) for l in result.labels] == [(l.text, l.layer, l.texttype) for l in expected.labels]
    assert set(top.get_polygons(by_spec=True)) == set(original)
