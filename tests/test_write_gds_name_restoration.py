"""GDS export must not leave temporary cell names in the live layout."""
import pathlib
import tempfile
import unittest

import gdspy

from phidl import Device


class TestWriteGdsNames(unittest.TestCase):
    def test_failed_export_restores_nested_duplicate_names(self):
        with tempfile.TemporaryDirectory() as work:
            root = Device("root original")
            child = Device("shared name")
            other = Device("shared name")
            child.add_polygon([(0, 0), (1, 0), (0, 1)])
            other.add_polygon([(0, 0), (2, 0), (0, 1)])
            root.add_ref(child)
            root.add_ref(other)
            expected_names = [d.name for d in (root, child, other)]
            with self.assertRaises(OSError):
                root.write_gds(str(pathlib.Path(work) / "missing" / "export.gds"), cellname="export")
            self.assertEqual([d.name for d in (root, child, other)], expected_names)
            path = pathlib.Path(work) / "ok.gds"
            root.write_gds(str(path), cellname="export")
            self.assertEqual([d.name for d in (root, child, other)], expected_names)
            lib = gdspy.GdsLibrary(infile=str(path))
            self.assertEqual(len(lib.cells), 3)
            self.assertIn("export", lib.cells)

    def test_no_auto_rename_failure(self):
        with tempfile.TemporaryDirectory() as work:
            root = Device("unique name")
            root.add_polygon([(0, 0), (1, 0), (0, 1)])
            with self.assertRaises(OSError):
                root.write_gds(str(pathlib.Path(work) / "missing" / "layout.gds"), auto_rename=False)
            self.assertEqual(root.name, "unique name")
