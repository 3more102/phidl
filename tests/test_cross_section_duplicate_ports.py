import pytest

import phidl.path as pp
from phidl import CrossSection


@pytest.mark.parametrize("port_name", ["same", 0, 17])
def test_repeated_port_in_one_section_is_rejected_atomically(port_name):
    section = CrossSection().add(width=2, ports=("in", "out"), name="existing")
    previous = section.sections.copy()
    with pytest.raises(ValueError, match="port named"):
        section.add(width=1, ports=(port_name, port_name), name="new")
    assert section.sections == previous
    assert section.ports == {"in", "out"}
    assert set(section.aliases) == {"existing"}
    section.add(ports=(port_name, None), name="new")
    assert set(section.extrude(pp.straight()).ports) == {"in", "out", port_name}


def test_unnamed_ports_remain_allowed():
    section = CrossSection().add(ports=(None, None))
    section.add(ports=("left", None))
    section.add(ports=(None, "right"))
    assert set(section.extrude(pp.straight()).ports) == {"left", "right"}
