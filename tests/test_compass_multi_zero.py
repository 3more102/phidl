import unittest

import numpy as np

import phidl.geometry as pg


class TestCompassMultiZero(unittest.TestCase):
    def test_explicit_zero_matches_omitted_edge(self):
        for edge in "NSEW":
            with self.subTest(edge=edge):
                D = pg.compass_multi(size=(12, 8), ports={edge: 0})
                self.assertEqual(D.ports, {})
                np.testing.assert_allclose(D.bbox, [[-6, -4], [6, 4]])

    def test_mixed_counts(self):
        for edge in "NSEW":
            with self.subTest(edge=edge):
                ports = dict(N=2, S=3, E=4, W=1)
                ports[edge] = 0
                expected = pg.compass_multi(size=(12, 8), ports={k: v for k, v in ports.items() if v})
                actual = pg.compass_multi(size=(12, 8), ports=ports)
                self.assertEqual(list(actual.ports), list(expected.ports))
                for k, port in expected.ports.items():
                    np.testing.assert_allclose(actual.ports[k].midpoint, port.midpoint)
                    self.assertEqual(actual.ports[k].width, port.width)
                    self.assertEqual(actual.ports[k].orientation, port.orientation)
