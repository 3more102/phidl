import gdspy
import numpy as np

from phidl import Device
from phidl import geometry as pg


def test_copy_preserves_label_presentation_and_properties(tmp_path):
    original = Device("original")
    source = original.add_label(
        "test", position=(2, -3), magnification=2, rotation=90,
        anchor="sw", layer=(17, 3)
    )
    source.properties[7] = "annotation"

    copied = pg.copy(original)
    label = copied.labels[0]

    assert label is not source
    assert label.magnification == 2
    assert label.rotation == 90
    assert label.anchor == source.anchor
    assert label.properties == {7: "annotation"}
    assert (label.layer, label.texttype) == (17, 3)
    np.testing.assert_array_equal(label.position, (2, -3))

    path = tmp_path / "copy.gds"
    copied.write_gds(path)
    imported = gdspy.GdsLibrary(infile=str(path)).top_level()[0].labels[0]
    assert imported.magnification == 2
    assert imported.rotation == 90
    assert imported.anchor == source.anchor
    assert imported.properties == source.properties

    label.position[0] = 100
    label.properties[7] = "changed"
    np.testing.assert_array_equal(source.position, (2, -3))
    assert source.properties == {7: "annotation"}
