import xml.etree.ElementTree as ET

import pytest

from phidl.utilities import load_lyp


def leaf(parent, tag, layer, name):
    node = ET.SubElement(parent, tag)
    ET.SubElement(node, "name").text = f"{layer}/2 - {name} - (description {name})"
    ET.SubElement(node, "source").text = f"{layer}/2@1"
    ET.SubElement(node, "fill-color").text = "#112233"
    ET.SubElement(node, "dither-pattern").text = "I2"


@pytest.mark.parametrize("depth", [1, 2, 3, 4])
def test_nested_groups_are_flattened_in_leaf_order(tmp_path, depth):
    root = ET.Element("layer-properties")
    group = ET.SubElement(root, "properties")
    for i in range(depth - 1):
        group = ET.SubElement(group, "group-members")
        ET.SubElement(group, "name").text = f"group {i}"
    leaf(group, "group-members", 7, "core")
    leaf(group, "group-members", 8, "cladding")
    leaf(root, "properties", 9, "label")
    p = tmp_path / "nested.lyp"
    ET.ElementTree(root).write(p, encoding="utf-8")
    layers = load_lyp(str(p))
    assert list(layers._layers) == ["core", "cladding", "label"]
    for name, layer in [("core", 7), ("cladding", 8), ("label", 9)]:
        assert layers[name].gds_layer == layer
        assert layers[name].gds_datatype == 2
        assert layers[name].description == f"description {name}"


def test_single_nested_leaf(tmp_path):
    root = ET.Element("layer-properties")
    group = ET.SubElement(root, "properties")
    subgroup = ET.SubElement(group, "group-members")
    leaf(subgroup, "group-members", 4, "leaf")
    p = tmp_path / "nested.lyp"
    ET.ElementTree(root).write(p, encoding="utf-8")
    assert load_lyp(str(p))["leaf"].gds_layer == 4
