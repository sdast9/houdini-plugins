"""Stress the packaged reader with missing blocks, rewritten files and malformed results."""

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import hou
import numpy as np

from test_readpvd_review_fixes_batch2 import (
    BASE, HEX, TET, module_hooks, new_reader, piece, write_pvd, write_vtu,
)
from test_readpvd_review_fixes_r2 import bundle


class ReadSequence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = BASE / "object_readPVD.1.0.hdanc"
        hou.hda.installFile(str(cls.library), oplibraries_file=None, force_use_assets=True)

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="sequence α ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.volume = self.field("volume.vtu", 987, 91)
        self.surface = self.field("surface.vtu", 23, 3)
        full = bundle(self.root / "both.vtm", Volume=self.volume, Surface=self.surface)
        absent = bundle(self.root / "missing.vtm", Volume=self.volume)
        pending = bundle(self.root / "pending.vtm", Volume=self.volume, Surface=self.root / "soon.vtu")
        self.pvd = write_pvd(self.root / "run.pvd", full, absent, pending, full)
        self.node, self.mod = new_reader("inspect_series", self.pvd)
        self.addCleanup(self.node.destroy)
        self.assertEqual(Path(self.node.type().definition().libraryFilePath()), self.library)
        self.node.setParms({"source_block": "Surface", "smooth_field": 0, "color_attrib": "scalar",
                            "update_playbar": 0, "remesh_mode": 0, "topo_frame": 0})
        self.frame = self.node.node("frame_data")

    def field(self, name, value, body):
        return write_vtu(self.root / name, piece(TET, point_fields={
            "scalar": [value] * 4, "body_ids": [body] * 4}))

    def values(self):
        self.frame.cook(force=True)
        return self.frame.geometry().pointFloatAttribValues("scalar")

    def test_block_identity_survives_gaps_and_late_files(self):
        m, n = self.mod, self.node
        expected = [23, None, None, 23]
        scan = [None if v is None else v[0] for _, _, v in m._scan_frames(n, str(self.pvd))]
        self.assertEqual(scan, expected)
        self.assertEqual(self.values(), (23,) * 4)
        self.assertEqual(m._available_body_ids(n), [3])
        n.setParms({"field_time_scope": "every", "visible_bodies": "3"})
        self.assertIn("2/4 frames", " ".join(m.color_field_menu({"node": n})))
        for frame in (1, 2):
            hou.setFrame(frame)
            m.sync_available_options({"node": n})
            self.assertEqual(m._selected_fields(n), ("Surface", {}))
            self.assertEqual(m._available_body_ids(n), [])
            self.assertEqual(n.evalParm("source_block"), "Surface")
            self.assertEqual(n.evalParm("color_attrib"), "scalar")
            self.assertEqual(n.evalParm("visible_bodies"), "3")
            self.assertIn("Surface unavailable", n.evalParm("availability_status"))
            self.assertTrue(n.evalParm("has_block_volume"))
            self.assertFalse(n.evalParm("has_block_surface"))
            with self.assertRaises(hou.OperationFailed):
                self.values()
            self.assertIn("Source Block 'Surface'", " ".join(self.frame.errors()))
        self.field("soon.vtu", 57, 3)
        n.parm("refresh").pressButton()
        self.assertEqual(hou.frame(), 2)
        self.assertEqual(self.frame.geometry().pointFloatAttribValues("scalar"), (57,) * 4)
        hou.setFrame(3)
        self.assertEqual(self.values(), (23,) * 4)
        n.parm("topo_frame").set(1)
        with self.assertRaises(hou.OperationFailed):
            n.node("topo_build").cook(force=True)
        self.assertIn("Topology Frame", " ".join(n.node("topo_build").errors()))

    def test_check_sequence_streams_without_moving_or_poisoning_interactive_cache(self):
        n, m = self.node, self.mod
        bad = self.root / "bad.vtu"
        bad.write_text("<VTKFile>")
        changed = write_vtu(self.root / "changed.vtu", piece(HEX, 12))
        more = write_pvd(self.root / "diagnose.pvd",
                         self.root / "both.vtm", self.root / "pending.vtm", self.root / "missing.vtm",
                         bundle(self.root / "invalid.vtm", Surface=bad),
                         bundle(self.root / "changed.vtm", Surface=changed),
                         *([self.root / "missing.vtm"] * 120))
        n.parm("PVD_file").set(str(more))
        hou.setFrame(2)
        keys = list(m._VTU_CACHE)
        before = (hou.frame(), hou.playbar.frameRange(), n.evalParm("source_block"),
                  n.evalParm("color_attrib"), n.evalParm("data_epoch"))
        report = m.sequence_report(n)
        self.assertEqual([report[k] for k in ("total", "readable", "missing", "invalid")],
                         [125, 2, 122, 1])
        self.assertEqual([report[k] for k in ("first", "last", "changes", "first_change")],
                         [0, 4, 1, 4])
        self.assertEqual(len(report["examples"]), 6)
        self.assertIn("soon.vtu", report["examples"][0])
        self.assertIn("not listed", report["examples"][1])
        self.assertIn("bad.vtu", report["examples"][2])
        with redirect_stdout(io.StringIO()) as messages:
            n.parm("check_sequence").pressButton()
        self.assertIn("2 of 125 steps readable", messages.getvalue())
        self.assertIn("Remeshing Mode", messages.getvalue())
        self.assertEqual(before, (hou.frame(), hou.playbar.frameRange(), n.evalParm("source_block"),
                                  n.evalParm("color_attrib"), n.evalParm("data_epoch")))
        self.assertEqual(keys, list(m._VTU_CACHE))
        progress = Mock()
        progress.updateLongProgress.side_effect = hou.OperationInterrupted("cancel")
        from contextlib import nullcontext
        with module_hooks(m, _progress=lambda _: nullcontext(progress)):
            self.assertIsNone(m.check_sequence({"node": n}))
        self.assertEqual(hou.frame(), 2)

    def test_replacement_with_identical_size_and_timestamp(self):
        m, n = self.mod, self.node
        self.assertEqual(self.values(), (23,) * 4)
        original = self.surface.stat()
        old_key = m._file_key(self.surface)
        replacement = self.field("replacement.vtu", 72, 3)
        self.assertEqual(replacement.stat().st_size, original.st_size)
        os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
        os.replace(replacement, self.surface)
        self.assertEqual(self.surface.stat().st_mtime_ns, original.st_mtime_ns)
        self.assertNotEqual(m._file_key(self.surface), old_key)
        self.assertTrue(m.stale_cooked_frames(n))
        m.refresh({"node": n})
        self.assertEqual(self.values(), (72,) * 4)
        self.assertFalse(m.stale_cooked_frames(n))

    def test_deleting_readers_releases_only_their_state(self):
        m = self.mod
        self.values()
        sid = self.node.sessionId()
        self.assertIn(sid, m._COOKED_FRAMES)
        for i in range(8):
            other, _ = new_reader("copy", self.pvd)
            other.node("frame_data").cook(force=True)
            old = other.sessionId()
            self.assertIn(old, m._COOKED_FRAMES)
            if i % 2:
                m.clear_cache({"node": other})
                self.assertIn(old, m._CACHE_CLEARED)
            m._FORCE_CURVES[old] = {"key": str(self.pvd)}
            m._FOLLOW_WATCHERS[old] = {"callback": None}
            chart = m._CHART_WINDOWS[old] = Mock()
            other.destroy()
            for cache in (m._COOKED_FRAMES, m._CACHE_CLEARED, m._CACHE_FRAME_BYTES,
                          m._FORCE_CURVES, m._FOLLOW_WATCHERS, m._CHART_WINDOWS):
                self.assertNotIn(old, cache)
            chart.close.assert_called_once()
            self.assertIn(sid, m._COOKED_FRAMES)
        self.assertEqual(self.values(), (23,) * 4)

    def test_damaged_timeline_and_run_summary_recover(self):
        m, n = self.mod, self.node
        output = self.root / "output"
        output.mkdir()
        pvd = output / "simulation.pvd"
        pvd.write_text(self.pvd.read_text().replace('file="', 'file="../'))
        n.setParms({"PVD_file": str(pvd), "time_mapping": "auto"})
        record = Path(m.scene_record_path(str(pvd)))
        record.parent.mkdir()
        valid = {"fps": 24, "start_frame": 1, "time_scale": 0.5, "t0": 0.0}
        for key, value in (("fps", 0), ("fps", -1), ("time_scale", 0),
                           ("time_scale", "NaN"), ("t0", "bad"), ("start_frame", "inf")):
            record.write_text(json.dumps({"schema": m.SCENE_RECORD_SCHEMA,
                                          "timeline": dict(valid, **{key: value})}))
            self.assertIsNone(m.time_mapping(n))
            self.assertEqual(m.playbar_range(n), (0, 3))
            n.parm("time_mapping").set("time")
            self.assertTrue(np.isfinite(m.entry_frame(n, 1)))
            n.parm("time_mapping").set("auto")
        record.write_text(json.dumps({"schema": m.SCENE_RECORD_SCHEMA, "timeline": valid}))
        self.assertEqual(m.entry_frame(n, 1), 49)
        manifest = output / "run-manifest.json"
        for damaged in ('{"completion": [1]}', '[', '{"steps":[{"stall_retunes":"bad"}]}',
                        '{"steps":[{"contact":42}]}'):
            manifest.write_text(damaged)
            self.assertIn("refresh", m.run_summary_text(n).lower())
            self.assertIn("Step 0", m.sim_time_text(n))
        manifest.write_text('{"completion":{"status":"completed","wall_seconds":12}}')
        self.assertIn("completed", m.run_summary_text(n))

    def test_check_sequence_rejects_unrenderable_points(self):
        write_vtu(self.surface, piece(TET * 1e45))
        report = self.mod.sequence_report(self.node)
        self.assertEqual((report["readable"], report["missing"], report["invalid"]), (0, 2, 2))
        self.assertIn("float32", str(report["examples"]))
        with self.assertRaises(hou.OperationFailed):
            self.values()
        self.assertIn("float32", " ".join(self.frame.errors()))

    def test_invalid_collection_and_geometry(self):
        m = self.mod
        for i, raw in enumerate(("nan", "-Inf", "Infinity", "wrong", "1e999")):
            path = self.root / f"bad{i}.pvd"
            path.write_text(f'<VTKFile><Collection><DataSet timestep="{raw}" file="a.vtu"/>'
                            '</Collection></VTKFile>')
            with self.assertRaisesRegex(m.VtuParseError, "timestep.*entry 0"):
                m.read_pvd(path)
        missing = self.root / "blank.pvd"
        missing.write_text('<VTKFile><DataSet timestep="0" file=" "/></VTKFile>')
        with self.assertRaisesRegex(m.VtuParseError, "no file"):
            m.read_pvd(missing)
        for label, content in (
            ("non-finite", piece(np.full_like(TET, np.inf))),
            ("PointData", piece(TET, point_fields={"body_ids": [0] * 5})),
            ("connectivity ids", piece(TET, conn=[0, 1, 2, 3, 0])),
        ):
            with self.assertRaisesRegex(m.VtuParseError, label):
                m.read_vtu(write_vtu(self.root / "bad.vtu", content))
        with self.assertRaisesRegex(m.VtuParseError, "CellData"):
            m._mesh_from_arrays(TET, np.arange(4), [0, 4], [10], {}, {"a": []}, True)
        # Intentional missing averaged obstacle rows remain supported.
        short = write_vtu(self.root / "averaged.vtu",
                          piece(TET, point_fields={"energy_avg": [1, 2, 3]}))
        np.testing.assert_array_equal(m.read_vtu(short)["point_data"]["energy_avg"], [1, 2, 3])


if __name__ == "__main__":
    unittest.main(verbosity=2)
