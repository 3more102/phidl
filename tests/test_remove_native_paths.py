"""Regression tests for deleting native GDS path objects."""
import gdspy
import numpy as np
import pytest

from phidl import Device
from phidl import geometry as pg


def _layout(kind):
    d = Device()
    d.add_polygon([(0, 0), (2, 0), (2, 2), (0, 2)], layer=1)
    if kind == "flex":
        unwanted = gdspy.FlexPath([(20, 0), (24, 0)], 2, layer=5, gdsii_path=True)
    else:
        unwanted = gdspy.RobustPath((20, 0), 2, layer=5, gdsii_path=True)
        unwanted.segment((24, 0))
    survivor = gdspy.FlexPath([(3, 1), (5, 1)], 1, layer=6, gdsii_path=True)
    d.add([unwanted, survivor])
    return d, unwanted, survivor


@pytest.mark.parametrize("kind", ["flex", "robust"])
def test_remove_path_updates_geometry_and_gds(kind, tmp_path):
    d, unwanted, survivor = _layout(kind)
    assert d.bbox[1, 0] == 24
    assert d.remove(unwanted) is d
    assert d.paths == [survivor]
    assert set(d.get_polygons(by_spec=True)) == {(1, 0), (6, 0)}
    np.testing.assert_allclose(d.bbox, [[0, 0], [5, 2]])
    filename = tmp_path / "layout.gds"
    d.write_gds(filename)
    loaded = pg.import_gds(filename)
    assert set(loaded.get_polygons(by_spec=True)) == {(1, 0), (6, 0)}


def test_remove_mixed_geometry():
    d, unwanted, survivor = _layout("flex")
    polygon = d.polygons[0]
    port = d.add_port(name="p")
    assert d.remove([unwanted, polygon, port]) is d
    assert d.paths == [survivor]
    assert not d.polygons and not d.ports
