"""Fractional fill tiles may not cross the requested bounding box."""

import unittest

import numpy as np

from phidl import Device
from phidl.geometry import fill_rectangle


class TestFillRectangleBounds(unittest.TestCase):
    def test_fractional_tiles(self):
        for width, height, dx, dy in [
            (4.25, 3.25, 1.5, 1.25),
            (0.75, 1.0, 0.5, 0.5),
            (4.0, 3.0, 1.0, 1.5),
            (0.75, 0.75, 1.0, 1.0),
        ]:
            with self.subTest(width=width, height=height, dx=dx, dy=dy):
                lower = np.array([-2.0, 3.0])
                upper = lower + [width, height]
                filled = fill_rectangle(
                    Device(),
                    fill_size=(dx, dy),
                    margin=0,
                    fill_layers=(1,),
                    fill_densities=(1,),
                    bbox=[lower, upper],
                )
                polys = filled.get_polygons()
                self.assertEqual(len(polys), int(width / dx) * int(height / dy))
                for polygon in polys:
                    self.assertTrue(np.all(polygon >= lower))
                    self.assertTrue(np.all(polygon <= upper))
