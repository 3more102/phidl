"""Removing a CellArray must remove its actual geometry and alias."""

import numpy as np
import pytest

from phidl import Device


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("aliased", [False, True])
def test_remove_array_preserves_other_geometry(nested, aliased):
    leaf = Device()
    leaf.add_polygon([(0, 0), (1, 0), (1, 2), (0, 2)], layer=(3, 4))
    root = Device()
    root.add_polygon([(0, 0), (-1, 0), (-1, -1), (0, -1)], layer=9)
    array = root.add_array(leaf, columns=3, rows=2, spacing=(5, 7),
                           alias="array" if aliased else None)
    array.move((100, 200))
    ref = root.add_ref(leaf, alias="single")
    ref.move((5, 7))
    top = Device()
    top.add_ref(root)
    layout = top if nested else root
    # Populate bbox cache before removal.
    assert layout.bbox[1][0] == pytest.approx(111)
    assert len(layout.get_polygons()) == 8
    assert root.remove(array) is root
    assert array not in root.references
    assert list(root.aliases) == ["single"]
    assert root.references == [ref]
    assert len(layout.get_polygons()) == 2
    np.testing.assert_allclose(layout.bbox, [[-1, -1], [6, 9]])
    assert len(leaf.get_polygons()) == 1


def test_remove_single_reference_control():
    root = Device()
    leaf = Device()
    leaf.add_polygon([(0, 0), (2, 0), (1, 1)])
    ref = root.add_ref(leaf, alias="single")
    root.remove(ref)
    assert not root.references
    assert not root.aliases
    assert not root.get_polygons()


def test_remove_array_not_owned_raises():
    leaf = Device()
    owner = Device()
    other = Device()
    array = owner.add_array(leaf)
    with pytest.raises(ValueError, match="cannot find"):
        other.remove(array)
