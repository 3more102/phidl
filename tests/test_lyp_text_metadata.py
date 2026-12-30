import xml.etree.ElementTree as ET

import pytest
from phidl import LayerSet
from phidl.utilities import write_lyp


@pytest.mark.parametrize("name,description", [
    ("Si & SiO2", "core < cladding"),
    ("A > B", "R&D"),
    ("guide <strip>", "oxide"),
    ("日本語 & العربية", "μm > nm"),
    ("普通", 'quotes "normal"'),
])
def test_label_text_roundtrips(tmp_path, name, description):
    layers = LayerSet()
    layers.add_layer(name, gds_layer=8, gds_datatype=2,
                     description=description, color="#abcdef")
    filename = str(tmp_path / "example.lyp")
    write_lyp(filename, layers)
    props = ET.parse(filename).getroot().find("properties")
    assert props.findtext("name") == f"8/2 - {name} - ({description})"
    assert props.findtext("fill-color") == "#abcdef"
    assert props.findtext("source") == "8/2@1"
