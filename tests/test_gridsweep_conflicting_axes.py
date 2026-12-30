import unittest

import phidl.geometry as pg


class TestGridsweepConflictingAxes(unittest.TestCase):
    def test_conflicting_parameters_fail_before_calling_generator(self):
        for size in (1, 2, 4):
            with self.subTest(size=size):
                called = []
                def generator(width=1, called=called):
                    called.append(width)
                    return pg.rectangle(size=(width, 1))
                with self.assertRaisesRegex(ValueError, "both axes"):
                    pg.gridsweep(
                        generator,
                        param_x={"width": list(range(1, size + 1))},
                        param_y={"width": [5, 6]},
                        label_layer=None,
                    )
                self.assertFalse(called)

    def test_independent_axes_and_shared_defaults_still_work(self):
        D = pg.gridsweep(pg.rectangle, param_x={"size": [(1, 2), (3, 4)]},
                         param_y=3, param_defaults={"size": (8, 8)}, label_layer=None)
        self.assertEqual(len(D.references), 6)
        self.assertEqual(sorted(round(r.area(), 8) for r in D.references), [2, 2, 2, 12, 12, 12])
