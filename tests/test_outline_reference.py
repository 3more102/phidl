import gdspy
import numpy as np
import pytest
from phidl import Device, geometry as pg


@pytest.mark.parametrize("backend", ["outline", "kl_outline"])
@pytest.mark.parametrize("rotation,reflect", [(0, False), (90, False), (30, True)])
def test_reference_open_ports(backend, rotation, reflect):
    base = pg.rectangle(size=(8, 3))
    base.add_port("left", (0, 1.5), 3, 180)
    base.add_port("right", (8, 1.5), 3, 0)
    parent = Device()
    ref = parent.add_ref(base)
    if reflect:
        ref.mirror((0, 0), (1, 0))
    ref.rotate(rotation)
    ref.move((17, -9))
    kwargs = {"num_cpu": 1} if backend == "kl_outline" else {}
    result = getattr(pg, backend)(ref, distance=0.5, open_ports=True, **kwargs)
    assert set(result.ports) == set(ref.ports)
    for name, port in ref.ports.items():
        np.testing.assert_allclose(result.ports[name].midpoint, port.midpoint)
        angle = np.deg2rad(port.orientation)
        probe = port.midpoint + 0.25*np.array([np.cos(angle), np.sin(angle)])
        assert not gdspy.inside([probe], result.get_polygons())[0]
    assert result.area() > 0


@pytest.mark.parametrize("backend", ["outline", "kl_outline"])
def test_reference_closed_ports_unchanged(backend):
    base = pg.compass(size=(8, 3))
    ref = Device().add_ref(base)
    kwargs = {"num_cpu": 1} if backend == "kl_outline" else {}
    result = getattr(pg, backend)(ref, distance=0.5, open_ports=False, **kwargs)
    assert not result.ports
    assert result.area() == pytest.approx(2*0.5*(8+3)+4*0.5**2, abs=1e-3)
