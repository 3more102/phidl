import numpy as np
import pytest

import phidl.path as pp
from phidl import Path


@pytest.mark.parametrize("wrapper", [list, tuple, lambda seq: [list(seq)]])
@pytest.mark.parametrize("angle", [37, -63, 90])
def test_single_segment_collection_matches_append(wrapper, angle):
    segment = pp.arc(radius=12, angle=angle, num_pts=720)
    segment.rotate(31).move((5, 12))
    original = segment.points.copy()
    expected = Path().append(segment)
    actual = Path(wrapper([segment]))
    assert np.allclose(actual.points, expected.points)
    assert actual.start_angle == expected.start_angle
    assert actual.end_angle == expected.end_angle
    assert np.array_equal(segment.points, original)


def test_multiple_and_empty_collections_preserve_contract():
    segment = pp.straight(length=5)
    actual = Path([segment, segment])
    assert actual.length() == pytest.approx(10)
    with pytest.raises(ValueError):
        Path([])
