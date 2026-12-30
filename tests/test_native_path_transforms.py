"""Verify native GDS path geometry follows whole-device transformations."""

import gdspy
import numpy as np
import pytest
from scipy.spatial.distance import cdist

from phidl import Device


def straight_path(path_type, multiple):
    kwargs = dict(
        layer=[11, 12] if multiple else [11],
        datatype=[3, 4] if multiple else [3],
        gdsii_path=True,
    )
    width = [1.0, 2.0] if multiple else [1.0]
    offset = [-2.0, 3.0] if multiple else [0.0]
    if path_type == "flex":
        return gdspy.FlexPath([(1.0, 2.0), (5.0, 2.0)], width, offset=offset, **kwargs)
    return gdspy.RobustPath((1.0, 2.0), width, offset=offset, **kwargs).segment(
        (5.0, 2.0)
    )


def transform_points(points, operation):
    if operation == "move":
        return points + [4.5, -3.0]
    if operation == "rotate":
        center = np.array([2.0, -1.0])
        a = np.deg2rad(37.0)
        matrix = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        return (points - center) @ matrix.T + center
    a = np.array([1.0, -2.0])
    direction = np.array([3.0, 4.0])
    direction /= np.linalg.norm(direction)
    matrix = 2 * np.outer(direction, direction) - np.eye(2)
    return (points - a) @ matrix.T + a


@pytest.mark.parametrize("multiple", [False, True])
@pytest.mark.parametrize("path_type", ["flex", "robust"])
@pytest.mark.parametrize("operation", ["move", "rotate", "mirror"])
def test_device_native_path_transform(operation, path_type, multiple):
    d = Device()
    path = straight_path(path_type, multiple)
    d.add(path)
    # Include a distinct ordinary polygon to verify mixed layout behavior.
    d.add_polygon([(0, 0), (1, 0), (0, 1)], layer=(20, 1))
    old = d.get_polygons(by_spec=True)
    saved_layers = list(path.layers)
    saved_datatypes = list(path.datatypes)
    path.properties[7] = "native"
    _ = d.bbox
    if operation == "move":
        assert d.move((4.5, -3.0)) is d
    elif operation == "rotate":
        assert d.rotate(37, center=(2, -1)) is d
    else:
        assert d.mirror((1, -2), (4, 2)) is d
    assert d.paths[0] is path
    assert path.gdsii_path
    assert path.layers == saved_layers
    assert path.datatypes == saved_datatypes
    assert path.properties == {7: "native"}
    assert d.get_polygons(by_spec=True).keys() == old.keys()
    new = d.get_polygons(by_spec=True)
    all_expected = []
    for spec in old:
        assert len(old[spec]) == len(new[spec])
        for i, old_points in enumerate(old[spec]):
            new_points = new[spec][i]
            expected = transform_points(old_points, operation)
            all_expected.append(expected)
            distances = cdist(expected, new_points)
            assert np.max(distances.min(axis=0)) < 1e-8
            assert np.max(distances.min(axis=1)) < 1e-8
    all_expected = np.concatenate(all_expected)
    np.testing.assert_allclose(
        d.bbox, [all_expected.min(axis=0), all_expected.max(axis=0)], atol=1e-8
    )
