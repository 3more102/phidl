"""GDS reference port metadata must follow the actual polygon transform."""

import numpy as np
import pytest

from phidl import Device
from phidl.device_layout import CellArray, DeviceReference


def port_triangle():
    device = Device("triangle")
    # Vertical edge from (2, 1) to (2, 3), with the tip outside the port.
    device.add_polygon([(2, 1), (2, 3), (5, 2)])
    device.add_port("edge", midpoint=(2, 2), width=2, orientation=0)
    return device


def check_port(port, polygon):
    midpoint = (polygon[0] + polygon[1]) / 2
    normal = polygon[2] - midpoint
    np.testing.assert_allclose(port.midpoint, midpoint, atol=1e-10)
    assert port.width == pytest.approx(np.linalg.norm(polygon[1] - polygon[0]))
    normal /= np.linalg.norm(normal)
    np.testing.assert_allclose(port.normal[1] - port.normal[0], normal, atol=1e-10)


@pytest.mark.parametrize("magnification", [None, 0.5, 2.5, 1.0])
@pytest.mark.parametrize("reflected", [False, True])
def test_reference_ports_match_polygon(magnification, reflected):
    parent = port_triangle()
    ref = DeviceReference(parent, origin=(11, 7), rotation=37,
                          x_reflection=reflected, magnification=magnification)
    top = Device("top")
    top.add(ref)
    poly = ref.get_polygons()[0]
    check_port(ref.ports["edge"], poly)
    check_port(top.get_ports()[0], poly)
    assert parent.ports["edge"].width == 2
    np.testing.assert_array_equal(parent.ports["edge"].midpoint, [2, 2])


@pytest.mark.parametrize("magnification", [None, 0.5, 2.5, 1.0])
@pytest.mark.parametrize("reflected", [False, True])
def test_array_and_nested_ports_match_polygons(magnification, reflected):
    leaf = port_triangle()
    mid = Device("mid")
    array = CellArray(leaf, 2, 3, (13, 17), origin=(1, 5),
                      rotation=23, x_reflection=reflected,
                      magnification=magnification)
    mid.add(array)
    top = Device("top")
    ref = DeviceReference(mid, origin=(7, -19), rotation=37,
                          magnification=1.5, x_reflection=True)
    top.add(ref)
    # Geometry order need not equal get_ports array traversal order.
    ports = top.get_ports()
    polygons = top.get_polygons()
    assert len(ports) == len(polygons) == 6
    available = list(polygons)
    for port in ports:
        i = min(range(len(available)), key=lambda i: np.linalg.norm(
            port.midpoint - (available[i][0] + available[i][1]) / 2))
        check_port(port, available.pop(i))
    assert {p.info["array_idx"] for p in ports} == {(i, j) for i in range(3) for j in range(2)}
