import itertools

import numpy as np
import pytest
from phidl import geometry as pg


@pytest.mark.parametrize("spacing", [0, 0.12, 0.25])
def test_packer_fractional_footprints(spacing):
    pytest.importorskip("rectpack")
    devices = [pg.rectangle(size=(1.09, 1.07)) for _ in range(8)]
    packed = pg.packer(devices, spacing=spacing, precision=0.1)
    refs = [ref for bin_ in packed for ref in bin_.references]
    assert len(refs) == len(devices)
    for bin_ in packed:
        for a, b in itertools.combinations(bin_.references, 2):
            # Separation along at least one axis, independent of packing order.
            gap = np.maximum(a.bbox[0] - b.bbox[1], b.bbox[0] - a.bbox[1])
            assert np.max(gap) >= spacing - 1e-12


def test_packer_rounding_respects_max_size():
    pytest.importorskip("rectpack")
    with pytest.raises(ValueError, match="larger than"):
        pg.packer([pg.rectangle(size=(1.09, 1.07))],
                  spacing=0, precision=0.1, max_size=(1.05, 1.05))
