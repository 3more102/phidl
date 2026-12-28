"""Headless rendering checks for an optional polygon-outline style."""

from unittest.mock import patch

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection

from phidl import Device, Layer, Path, quickplot, set_quickplot_options
from phidl.quickplotter import _quickplot_options


def _geometry():
    device = Device()
    polygon = device.add_polygon([(1, 1), (2, 1), (2, 2), (1, 2)], layer=61)
    device.add_polygon([(3, 1), (4, 1), (4, 2), (3, 2)], layer=62)
    device.add_port("left", midpoint=(1, 1.5), width=1, orientation=180)
    top = Device()
    reference = top.add_ref(device).move((8, 1))
    array = top.add_array(device, columns=2, rows=1, spacing=(8, 8))
    array.move((8, 8))
    return device, reference, array, polygon


def _render(item):
    quickplot(item)
    figure = plt.gcf()
    figure.canvas.draw()
    ax = figure.axes[0]
    collections = [c for c in ax.collections if isinstance(c, PolyCollection)]
    assert collections
    # Copy arrays before the figure is cleared on the next call.
    styles = [
        (
            c.get_facecolors().copy(),
            c.get_edgecolors().copy(),
            [p.vertices.copy() for p in c.get_paths()],
        )
        for c in collections
    ]
    return styles, ax.get_xlim(), ax.get_ylim(), len(ax.lines)


def test_quickplot_polygon_edges_opt_out():
    with patch.dict(_quickplot_options), patch.dict(Layer.layer_dict):
        Layer(gds_layer=61, color="#2c78bc", alpha=0.3)
        Layer(gds_layer=62, color="#45a278", alpha=0.8)
        set_quickplot_options(
            new_window=True, blocking=False, interactive_zoom=False,
            show_ports=True, show_subports=True,
        )
        try:
            for item in _geometry():
                set_quickplot_options(show_polygon_edges=True)
                visible = _render(item)
                set_quickplot_options(show_polygon_edges=False)
                hidden = _render(item)
                # Unspecified options are unchanged: a call setting another option
                # does not silently turn the edges on.
                set_quickplot_options(blocking=False)
                persistent = _render(item)
                set_quickplot_options(show_polygon_edges=True)
                restored = _render(item)
                assert visible[1:] == hidden[1:] == persistent[1:] == restored[1:]
                assert len(visible[0]) == len(hidden[0]) == len(persistent[0])
                for a, b, c, d in zip(visible[0], hidden[0], persistent[0], restored[0]):
                    assert a[1].size > 0
                    np.testing.assert_allclose(a[1][:, :3], 0)
                    assert b[1].size == c[1].size == 0
                    np.testing.assert_array_equal(a[1], d[1])
                    for variant in (b, c, d):
                        np.testing.assert_array_equal(a[0], variant[0])
                        assert len(a[2]) == len(variant[2])
                        for expected, actual in zip(a[2], variant[2]):
                            np.testing.assert_array_equal(expected, actual)
        finally:
            plt.close("all")


def test_quickplot_polygon_edges_leave_path_and_ports_drawn():
    with patch.dict(_quickplot_options):
        device, _, _, _ = _geometry()
        path = Path([(6, 6), (9, 6), (9, 10)])
        set_quickplot_options(
            new_window=True, blocking=False, interactive_zoom=False,
            show_ports=True, show_subports=True,
        )
        try:
            set_quickplot_options(show_polygon_edges=True)
            visible = _render([device, path])
            set_quickplot_options(show_polygon_edges=False)
            hidden = _render([device, path])
            assert visible[3] >= 5
            assert visible[3] == hidden[3]
            assert visible[1:3] == hidden[1:3]
            assert all(style[1].size == 0 for style in hidden[0])
        finally:
            plt.close("all")


def test_quickplot_polygon_default_is_black():
    with patch.dict(_quickplot_options):
        # Existing callers may still pass the original seven arguments
        # positionally. Omission leaves the initial default unchanged.
        set_quickplot_options(False, False, False, True, False, 1.4, False)
        try:
            device, _, _, _ = _geometry()
            styles, _, _, _ = _render(device)
            for facecolors, edgecolors, _ in styles:
                assert facecolors.size > 0 and edgecolors.size > 0
                np.testing.assert_allclose(edgecolors[:, :3], 0)
        finally:
            plt.close("all")
