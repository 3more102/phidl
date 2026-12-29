"""Path.interpolate returns NaN for unsupported arc lengths."""

import warnings

import numpy as np
import pytest

from phidl import Path


@pytest.mark.parametrize("distance", [-0.5, 5.5, -np.inf, np.inf, np.nan])
def test_out_of_range_scalar(distance):
    path = Path([(0, 0), (3, 0), (3, 2)])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        point, angle = path.interpolate(distance)

    assert point.shape == (1, 2)
    assert np.ndim(angle) == 0
    assert np.isnan(point).all()
    assert np.isnan(angle)


def test_mixed_valid_invalid_distances_preserve_order():
    path = Path([(0, 0), (3, 0), (3, 2)])
    distances = [2.0, -0.5, 3.0, np.nan, 5.0, np.inf, 0.0, 4.0, 5.1]
    expected = np.array([
        [2, 0], [np.nan, np.nan], [3, 0], [np.nan, np.nan], [3, 2],
        [np.nan, np.nan], [0, 0], [3, 1], [np.nan, np.nan],
    ])
    expected_angle = [0, np.nan, 90, np.nan, 90, np.nan, 0, 90, np.nan]

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        point, angle = path.interpolate(distances)

    np.testing.assert_allclose(point, expected, equal_nan=True)
    np.testing.assert_allclose(angle, expected_angle, equal_nan=True)


@pytest.mark.parametrize("offset", [-1.5, 0, 2.0])
def test_straight_offset_and_boundary_controls(offset):
    path = Path([(2, 3), (5, 3), (7, 3)])
    distances = [0.0, 1.0, 3.0, 4.5, 5.0]
    point, angle = path.interpolate(distances, offset=offset)
    np.testing.assert_allclose(point, np.column_stack((
        np.array(distances) + 2, np.full(5, 3 - offset)
    )))
    np.testing.assert_allclose(angle, np.zeros(5), atol=1e-9)


def test_empty_distance_vector():
    path = Path([(0, 0), (3, 0)])
    point, angle = path.interpolate([])
    assert point.shape == (0, 2)
    assert angle.shape == (0,)
