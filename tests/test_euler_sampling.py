import numpy as np
import pytest
from phidl import path

@pytest.mark.parametrize("angle", [1, -1, 45, -45, 90])
@pytest.mark.parametrize("p", [0.01, 0.5, 1])
@pytest.mark.parametrize("effective", [False, True])
def test_euler_sparse_samples_preserve_endpoints(angle, p, effective):
    reference = path.euler(radius=3, angle=angle, p=p, use_eff=effective, num_pts=36000)
    sparse = path.euler(radius=3, angle=angle, p=p, use_eff=effective, num_pts=4)
    np.testing.assert_allclose(sparse.points[0], [0, 0], atol=1e-12)
    np.testing.assert_allclose(sparse.points[-1], reference.points[-1], rtol=1e-9, atol=1e-10)
    assert np.all(np.linalg.norm(np.diff(sparse.points, axis=0), axis=1) > 0)
