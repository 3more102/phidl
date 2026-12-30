"""Use the actual GDS label text for length checks."""
import warnings

import gdspy
import numpy as np
import pytest

from phidl import Device


@pytest.mark.parametrize("text", [17, 0.25, np.int64(-42), True])
def test_non_string_label_gds_roundtrip(text, tmp_path):
    d = Device()
    label = d.add_label(text, position=(4, 5), layer=(12, 3))
    assert label.text == str(text)
    path = tmp_path / "label.gds"
    d.write_gds(path)
    restored = gdspy.GdsLibrary(infile=str(path)).top_level()[0].labels[0]
    assert restored.text == str(text)
    assert restored.layer == 12 and restored.texttype == 3


class RenderedLabel:
    def __len__(self):
        return 1

    def __str__(self):
        return "x" * 1023


def test_length_warning_uses_rendered_text():
    with pytest.warns(UserWarning, match="exceeds 1023 characters"):
        assert Device().add_label(RenderedLabel()).text == "x" * 1023


def test_short_rendered_label_no_spurious_warning():
    class ShortRendered:
        def __len__(self):
            return 1024

        def __str__(self):
            return "short"

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert Device().add_label(ShortRendered()).text == "short"


def test_disabled_label_skips_text_conversion():
    class NoConversion:
        def __str__(self):
            raise AssertionError("String conversion is unnecessary")

    d = Device()
    assert d.add_label(NoConversion(), layer=None) is None
    assert not d.labels
