"""Cross-asset checks for imported diagnostics, inspection and Gmsh export.

Run with hython after src/build_all.py. All work takes place in a temporary
directory. These tests install the release libraries for this process only.
"""

from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import hou
import numpy as np

from test_msh_review_fixes import BASE, CUBE, msh22
from common.msh_parser import read_msh


READER = "MSH_Reader::3.0"
WRITER = "writeMSH::2"
POLY = "stevenabramowitch::dev::PolyFEM::2.0"
TET = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
VOLUME = (4, (17, 1), (1, 2, 3, 4))
HEX = (5, (8, 1), tuple(range(1, 9)))


class InspectMesh(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for lib in ("sop_MSH_Reader.3.0", "sop_writeMSH.2",
                    "object_stevenabramowitch.dev.PolyFEM.2.0"):
            hou.hda.installFile(str(BASE / (lib + ".hdanc")), oplibraries_file=None,
                                force_use_assets=True)

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="mesh α ")))
        self.source = self.root / "file Ω.msh"
        self.dest = self.root / "not created" / "body.msh"
        self.obj = hou.node("/obj").createNode("geo", run_init_scripts=False)
        self.addCleanup(self.obj.destroy)
        self.reader = self.obj.createNode(READER, exact_type_name=True)
        self.writer = self.obj.createNode(WRITER, exact_type_name=True)
        self.writer.setInput(0, self.reader)
        self.mod = self.writer.hdaModule()

    def load(self, points, elements, **kwargs):
        self.source.write_bytes(msh22(points, elements, **kwargs))
        self.reader.parm("File").set(str(self.source))
        self.reader.parm("reload").pressButton()
        g = self.reader.geometry()
        self.assertIsNotNone(g, self.reader.errors())
        self.assertFalse(self.reader.errors())
        return g

    def test_invalid_mixed_cells_use_primitive_indices_and_reset(self):
        # File order is hex, tet, tet. The SOP builds the two tets first.
        bad = (4, (2, 1), (1, 4, 2, 5))
        good = (4, (3, 1), (2, 3, 4, 6))
        g = self.load(CUBE, [HEX, bad, good], binary=True)
        self.assertEqual(g.attribValue("msh_invalid_cell_count"), 1)
        group = g.findPrimGroup("msh_invalid_cells")
        self.assertEqual([p.number() for p in group.prims()], [0])
        self.assertEqual(group.prims()[0].intAttribValue("msh_physical_tag"), 2)
        self.assertEqual(g.attribValue("msh_precision_loss_count"), 0)
        self.assertIn("msh_invalid_cells", self.reader.evalParm("mesh_summary"))
        with redirect_stdout(io.StringIO()) as buf:
            self.reader.parm("mesh_report").pressButton()
        self.assertIn(str(self.source), buf.getvalue())
        self.assertIn("msh_invalid_cells", buf.getvalue())
        g = self.load(CUBE, [HEX, good])
        self.assertIsNone(g.findPrimGroup("msh_invalid_cells"))
        self.assertEqual(g.attribValue("msh_invalid_cell_count"), 0)
        self.assertIn("1 × 1 × 1", self.reader.evalParm("mesh_summary"))
        self.assertFalse(any(a.name().startswith("__msh_") for a in g.globalAttribs()))

    def test_interior_hex_failure_and_ambiguous_case_are_distinct(self):
        u, v, w = np.asarray(CUBE, dtype=float).T
        # det J=(w-.2)(w-.3) is positive at corners and the center.
        folded = np.column_stack(((w - .2) * u, (w - .3) * v, w))
        # det J=(w-.25)^2+.01 > 0, provably valid on refinement.
        valid = np.column_stack(((w - .25) * u - .1*v, .1*u + (w - .25)*v, w))
        # det J=(w-1/3)^2+1e-12 > 0. The bounded test must leave a
        # genuinely undecided result, not infer a fold or certify it.
        near = np.column_stack(((w - 1/3) * u - 1e-6*v, 1e-6*u + (w - 1/3)*v, w))
        poly = hou.node("/obj").createNode(POLY, exact_type_name=True)
        self.addCleanup(poly.destroy)
        write = poly.hdaModule()._write_sop_volume_msh
        g = self.load(folded, [HEX])
        self.assertEqual(g.attribValue("msh_invalid_cell_count"), 1)
        self.assertEqual(g.attribValue("msh_uncertain_hex_count"), 0)
        target = self.root / "solid.msh"
        target.write_bytes(b"saved")
        with self.assertRaisesRegex(hou.NodeError, "folded"):
            write(g, str(target))
        self.assertEqual(target.read_bytes(), b"saved")
        # An additional fold between the original quarter-plane samples.
        # Exercise all axes and both global orientation signs.
        for perm in [(0, 1, 2), (1, 2, 0), (2, 0, 1)]:
            rotated = np.column_stack([u, v, w])[:, perm]
            x, y, t = rotated.T
            cells = np.column_stack(((t - .123)*x, (t - .128)*y, t))
            for direction in (1, -1):
                coords = cells * [direction, 1, 1]
                g = self.load(coords, [HEX])
                self.assertEqual(g.attribValue("msh_invalid_cell_count"), 1)
                with self.assertRaisesRegex(hou.NodeError, "folded"):
                    write(g, str(target))
                self.assertEqual(target.read_bytes(), b"saved")
        g = self.load(valid, [HEX])
        self.assertEqual(g.attribValue("msh_invalid_cell_count"), 0)
        self.assertEqual(g.attribValue("msh_uncertain_hex_count"), 0)
        self.assertEqual(write(g, str(target))["n_uncertain"], 0)
        g = self.load(near, [HEX])
        self.assertEqual(g.attribValue("msh_invalid_cell_count"), 0)
        self.assertEqual(g.attribValue("msh_uncertain_hex_count"), 1)
        self.assertEqual(g.findPrimGroup("msh_uncertain_hexes").primCount(), 1)
        self.assertEqual(write(g, str(target))["n_uncertain"], 1)
        self.assertEqual(len(read_msh(target)["cells"]["hex"]["corners"]), 1)

    def test_precision_loss_reload_and_recovery(self):
        g = self.load(np.asarray(TET) + 2**25, [VOLUME])
        self.assertEqual(g.attribValue("msh_invalid_cell_count"), 0)
        self.assertEqual(g.attribValue("msh_precision_loss_count"), 1)
        self.assertEqual(g.findPrimGroup("msh_precision_loss").primCount(), 1)
        for payload, text in ((b"broken", "MSH"),
                              (msh22(np.asarray(TET) * 1e45, [VOLUME]), "float32")):
            self.source.write_bytes(payload)
            self.reader.parm("reload").pressButton()
            self.assertIsNone(self.reader.geometry())
            self.assertIn(text, self.reader.evalParm("mesh_summary"))
            self.assertNotIn("Traceback", self.reader.evalParm("mesh_summary"))
        self.assertEqual(self.load(TET, [VOLUME]).attribValue("msh_precision_loss_count"), 0)
        self.assertNotIn("failed", self.reader.evalParm("mesh_summary").lower())

    def test_preview_and_original_groups_round_trip(self):
        g = self.load(TET + [(0, 0, -1)], [VOLUME, (4, (0, 2), (1, 3, 2, 5))],
                      names=[(3, 17, "Body Ω"), (2, 17, "Boundary")])
        expected = g.pointFloatAttribValues("P")
        self.writer.setParms({"file_to_save": str(self.dest), "tag_attribute": "auto"})
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(self.mod.check_mesh(self.writer)["tag_attribute"], "Entity")
            self.writer.parm("tag_attribute").set("msh_physical_tag")
            self.writer.parm("check_mesh").pressButton()
            stats = self.mod.check_mesh(self.writer)
        self.assertIn("No file was written", buf.getvalue())
        self.assertFalse(self.dest.parent.exists())
        self.assertEqual(stats["tags"], [0, 17])
        self.assertEqual(stats["n_names"], 1)
        self.writer.parm("export").pressButton()
        mesh = read_msh(self.dest)
        np.testing.assert_array_equal(mesh["cells"]["tet"]["entity"], [17, 0])
        self.assertEqual(mesh["physical_names"], {(3, 17): "Body Ω"})
        self.assertEqual(self.writer.geometry().pointFloatAttribValues("P"), expected)
        self.dest.chmod(0o640)
        first = self.dest.read_bytes()
        self.writer.parm("export").pressButton()
        self.assertEqual(self.dest.read_bytes(), first)
        self.assertEqual(self.dest.stat().st_mode & 0o777, 0o640)
        with patch("os.replace", side_effect=OSError("read-only destination")):
            with self.assertRaisesRegex(hou.NodeError, "read-only destination"):
                self.mod.save_geo(self.writer)
        self.assertEqual(self.dest.read_bytes(), first)
        self.assertEqual(list(self.dest.parent.iterdir()), [self.dest])

    def test_invalid_attribute_and_protected_paths(self):
        self.load(TET, [VOLUME])
        attr = self.obj.createNode("attribwrangle")
        attr.setInput(0, self.reader)
        attr.setParms({"class": 1, "snippet": "f@weight=1.5; i[]@array=array(5,7);"})
        self.writer.setInput(0, attr)
        self.writer.parm("file_to_save").set(str(self.dest))
        for name in ("missing", "weight", "array"):
            self.writer.parm("tag_attribute").set(name)
            with self.assertRaisesRegex(hou.NodeError, "scalar"):
                self.mod.check_mesh(self.writer)
            with self.assertRaisesRegex(hou.NodeError, "scalar"):
                self.mod.save_geo(self.writer)
        self.assertFalse(self.dest.parent.exists())
        self.writer.parm("tag_attribute").set("auto")
        for suffix in (".hip", ".hipnc", ".HDAnc", ".otl"):
            target = self.root / ("safe" + suffix)
            target.write_bytes(b"saved")
            self.writer.parm("file_to_save").set(str(target))
            with self.assertRaisesRegex(hou.NodeError, "Cannot replace"):
                self.mod.save_geo(self.writer)
            self.assertEqual(target.read_bytes(), b"saved")

    def test_bulk_and_primitive_paths_match_after_deletions(self):
        """Sparse internal offsets, nonmonotone tags and reversed local order."""
        for family, corners, kind, etype in (
                ("tet", TET, hou.primType.Tetrahedron, 4),
                ("hex", CUBE, hou.primType.Hexahedron, 5)):
            with self.subTest(family=family):
                n = 337
                k = len(corners)
                xyz = np.tile(np.asarray(corners), (n, 1))
                xyz[:, 0] += np.repeat(2*np.arange(n), k)
                elements = []
                for index in np.random.default_rng(301).permutation(n).tolist():
                    order = np.arange(k)
                    if index % 3 == 0:
                        order = (order[[0, 1, 3, 2]] if k == 4
                                 else order[[4, 5, 6, 7, 0, 1, 2, 3]])
                    elements.append((etype, (index % 11, 2), tuple(index*k + order + 1)))
                g = hou.Geometry()
                g.merge(self.load(xyz, elements))
                g.deletePrims(g.prims()[::7], False)
                self.assertGreater(g.primCount(), 256)
                type_id, actual = self.mod._bulk_sop_vertices(g, {kind: (etype, k)})
                self.assertEqual(type_id, etype)
                expected = np.array([[v.point().number() for v in p.vertices()] for p in g.prims()])
                if k == 8:
                    expected = expected[:, [0, 1, 3, 2, 4, 5, 7, 6]]
                np.testing.assert_array_equal(actual, expected)
                write = self.mod._write_sop_volume_msh
                settings = dict(allow_tag_zero=True, tag_attribute="msh_physical_tag")
                bulk_path, slow_path = self.root / "bulk.msh", self.root / "slow.msh"
                fast = write(g, str(bulk_path), **settings)
                attr = "__polyfem_vertex_point"
                self.assertIsNone(g.findPointAttrib(attr))
                self.assertIsNone(g.findVertexAttrib(attr))
                # A same-named user attribute must force the independent path.
                g.addAttrib(hou.attribType.Vertex, attr, 91)
                self.assertIsNone(self.mod._bulk_sop_vertices(g, {kind: (etype, k)}))
                self.assertEqual(fast, write(g, str(slow_path), **settings))
                self.assertEqual(set(g.vertexIntAttribValues(attr)), {91})
                self.assertEqual(bulk_path.read_bytes(), slow_path.read_bytes())
                self.assertEqual(fast["n_hexes" if k == 8 else "n_tets"], g.primCount())


if __name__ == "__main__":
    unittest.main(verbosity=2)
