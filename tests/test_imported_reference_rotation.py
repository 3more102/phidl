import gdspy
import numpy as np
import pytest

import phidl.geometry as pg


@pytest.mark.parametrize("kind", ["reference", "array"])
@pytest.mark.parametrize("operation", ["rotate", "mirror"])
def test_transform_imported_reference_without_angle(tmp_path, kind, operation):
    lib = gdspy.GdsLibrary()
    child = lib.new_cell("child_" + kind + operation)
    child.add(gdspy.Polygon([(0, 0), (3, 0), (1, 2)], layer=7))
    top = lib.new_cell("top_" + kind + operation)
    if kind == "array":
        ref = gdspy.CellArray(child, 3, 2, (6, 5), origin=(7, 11))
    else:
        ref = gdspy.CellReference(child, origin=(7, 11))
    assert ref.rotation is None
    top.add(ref)
    path = tmp_path / "implicit_angle.gds"
    lib.write_gds(str(path))

    device = pg.import_gds(str(path))
    imported = device.references[0]
    before = np.array(imported.get_polygons())
    center = np.array([2, -3])
    if operation == "rotate":
        imported.rotate(90, center=center)
        expected = (before - center) @ np.array([[0, 1], [-1, 0]]) + center
    else:
        imported.mirror(p1=center, p2=center + [1, 0])
        expected = (before - center) * [1, -1] + center
    np.testing.assert_allclose(np.array(imported.get_polygons()), expected, atol=1e-12)
