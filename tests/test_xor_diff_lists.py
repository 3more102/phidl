import pytest

import phidl.geometry as pg
from phidl import Device


def rectangle_at(x, y, layer):
    d = pg.rectangle(size=(4, 3), layer=layer)
    d.move((x, y))
    return d


@pytest.mark.parametrize("references", [False, True])
def test_list_operands_by_layer(references):
    a = [rectangle_at(0, 0, (1, 2)), rectangle_at(0, 0, (7, 3))]
    b = [rectangle_at(2, 0, (1, 2)), rectangle_at(0, 0, (9, 4))]
    if references:
        parent = Device()
        a = [parent.add_ref(d) for d in a]
        b = [parent.add_ref(d) for d in b]
    assert pg.xor_diff(a, b).area(by_spec=True) == {
        (1, 2): 12, (7, 3): 12, (9, 4): 12
    }


def test_empty_list_and_single_device():
    a = rectangle_at(0, 0, (3, 4))
    assert pg.xor_diff([], a).area(by_spec=True) == {(3, 4): 12}
    assert pg.xor_diff(a, []).area(by_spec=True) == {(3, 4): 12}
    assert pg.xor_diff([], []).area(by_spec=True) == {}


def test_single_devices_unchanged():
    a = rectangle_at(0, 0, (1, 2))
    b = rectangle_at(2, 0, (1, 2))
    assert pg.xor_diff(a, b).area(by_spec=True) == {(1, 2): 12}
