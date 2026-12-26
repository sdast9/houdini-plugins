"""Read-only setup checks, solver identification and safe scene write regressions."""

from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

import hou

from test_polyfem_hda import BASE, POLYFEM_BIN


class SetupInspection(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = Path(BASE) / "object_stevenabramowitch.dev.PolyFEM.2.0.hdanc"
        hou.hda.installFile(str(cls.library), oplibraries_file=None, force_use_assets=True)

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="setup α ")))
        self.work = self.root / "new simulation"
        self.node = hou.node("/obj").createNode("stevenabramowitch::dev::PolyFEM::2.0",
                                               exact_type_name=True)
        self.addCleanup(self.node.destroy)
        self.mod = self.node.hdaModule()
        self.assertEqual(Path(self.node.type().definition().libraryFilePath()), self.library)
        self.node.setParms({"working_dir": str(self.work), "polyfem_bin": POLYFEM_BIN})

    def test_new_mechanics_solver_default_and_explicit_override(self):
        preferred = str(self.root / "default solver")
        override = str(self.root / "explicit solver")
        for shared, mechanics, expected in (
            (None, None, ""),
            (None, preferred, preferred),
            ("   ", " " + preferred + " ", preferred),
            (override, preferred, override),
            (override, None, override),
        ):
            with self.subTest(shared=shared, mechanics=mechanics), patch.dict(os.environ):
                for key, value in (("POLYFEM_BIN", shared), ("POLYFEM_MECHANICS_BIN", mechanics)):
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value
                with patch.object(subprocess, "run") as launch:
                    node = hou.node("/obj").createNode(self.node.type().name(), exact_type_name=True)
                    self.addCleanup(node.destroy)
                    launch.assert_not_called()
                self.assertEqual(node.parm("polyfem_bin").unexpandedString(), expected)
                self.assertEqual(node.parm("working_dir").unexpandedString(), "$HIP/polyfem/$OS/")
                self.assertEqual(node.evalParm("forces_fields"), 1)
                self.assertEqual(node.node("output").input(0), node.node("all"))
                self.assertEqual(self.node.parm("polyfem_bin").unexpandedString(), POLYFEM_BIN)

    def test_directory_checks_and_warnings_do_not_run_solver(self):
        def directory_issues():
            report = self.mod.check_setup(self.node)
            return [s for s in report["errors"] if "Working Directory" in s]

        with patch.object(subprocess, "run") as run:
            self.assertFalse(directory_issues())
            self.assertFalse(self.work.exists())
            self.work.write_bytes(b"file")
            self.assertIn(str(self.work), str(directory_issues()))
            self.node.parm("working_dir").set(str(self.work / "nested"))
            self.assertIn(str(self.work), str(directory_issues()))
            self.assertEqual(self.work.read_bytes(), b"file")
            self.work.unlink()
            self.node.parm("working_dir").set(str(self.work))
            self.work.mkdir()
            for name in ("input", "output"):
                f = self.work / name
                f.write_bytes(b"file")
                self.assertIn(str(f), str(directory_issues()))
                self.assertEqual(f.read_bytes(), b"file")
                f.unlink()
            (self.work / "input" / "params.json").mkdir(parents=True)
            self.assertIn("params.json", str(directory_issues()))
            run.assert_not_called()
        text = self.mod.setup_report_text({"warnings": ["check units"], "errors": [], "notes": []})
        self.assertIn("No errors. Review 1 warning", text)
        self.assertNotIn("Fix 0 errors", text)

    def test_inspect_real_solver_and_compare_manifest(self):
        with open(POLYFEM_BIN, "rb") as exe:
            sha = hashlib.file_digest(exe, "sha256").hexdigest()
        info = json.loads(subprocess.check_output([POLYFEM_BIN, "--build_info"], timeout=10))
        rev = info["sources"]["polyfem"]["commit"]
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.node.parm("solver_info").pressButton()
        for phrase in (sha, rev, str(self.library), "No readable run manifest"):
            self.assertIn(phrase, buf.getvalue())
        self.assertFalse(self.work.exists())
        manifest = self.work / "output" / "run-manifest.json"
        manifest.parent.mkdir(parents=True)
        for recorded, phrase in ((sha, "Matches the executable"),
                                 (sha.upper(), "Matches the executable"),
                                 ("0" * 64, "Different executable"),
                                 ("incomplete", "No executable hash"),
                                 (None, "No executable hash")):
            data = {"process": {"executable": {"sha256": recorded}}, "build": info}
            manifest.write_text(json.dumps(data))
            before = manifest.read_bytes()
            self.assertIn(phrase, self.mod.solver_info_text(self.node))
            self.assertEqual(manifest.read_bytes(), before)

    def test_solver_info_errors_are_actionable(self):
        self.node.parm("polyfem_bin").set(str(self.root / "missing"))
        with self.assertRaisesRegex(hou.NodeError, "PolyFEM Binary"):
            self.mod.solver_info_text(self.node)
        self.node.parm("polyfem_bin").set(POLYFEM_BIN)
        with patch.object(subprocess, "run", side_effect=subprocess.TimeoutExpired("solver", 5)):
            with self.assertRaisesRegex(hou.NodeError, "timed out"):
                self.mod.solver_info_text(self.node)
        for answer, text in ((subprocess.CompletedProcess([], 2, ""), "exit 2"),
                             (subprocess.CompletedProcess([], 0, "{}"), "source information"),
                             (subprocess.CompletedProcess([], 0, "not JSON"), "Could not inspect")):
            with patch.object(subprocess, "run", return_value=answer):
                with self.assertRaisesRegex(hou.NodeError, text):
                    self.mod.solver_info_text(self.node)

    def test_partial_and_wrong_shape_run_files(self):
        output = self.work / "output"
        output.mkdir(parents=True)
        record = output / self.mod._RUN_RECORD
        manifest = output / "run-manifest.json"
        for value in ("[", "[1]", "42", '"text"', '{"started": "not a timestamp"}',
                      '{"started": 1e999}', '{"log": ["wrong type"]}'):
            record.write_text(value)
            manifest.write_text(value)
            self.assertIsNone(self.mod.active_run(self.node))
            self.assertIsNone(self.mod.reattach_run(self.node))
            self.assertEqual(record.read_text(), value)
            self.assertEqual(manifest.read_text(), value)

    def test_reopened_run_reports_solver_duration_not_scene_age(self):
        output = self.work / "output"
        output.mkdir(parents=True)
        started = time.time() - 7200
        (output / self.mod._RUN_RECORD).write_text(json.dumps({"started": started}))
        manifest = output / "run-manifest.json"
        for duration, expected in ((3.5, "Completed in 3 s"), (0, "Completed in 0 s"),
                                   (None, "Completed ("), (False, "Completed ("),
                                   (-1, "Completed ("), ("1", "Completed ("),
                                   (float("inf"), "Completed (")):
            manifest.write_text(json.dumps({"completion": {
                "status": "completed", "wall_seconds": duration, "exit_status": 0}}))
            run = self.mod.reattach_run(self.node)
            self.assertEqual(run["result"], (0, None))
            status = self.node.evalParm("run_status")
            self.assertTrue(status.startswith(expected), status)
            self.assertNotIn("2 h", status)
        manifest.write_text(json.dumps({"process": {"pid": 456},
                                        "completion": {"status": "completed",
                                                       "wall_seconds": 90}}))
        self.assertIsNone(self.mod._completion_seconds(dict(run, pid=123)))
        self.assertIsNone(self.mod._completion_seconds(dict(run, started=time.time() + 10)))
        self.assertIn("2 h", self.mod.run_status_text(dict(run, result=None, pid=123),
                                                      now=started + 7200))

    def test_overrides_and_failed_staging_leave_json_untouched(self):
        parm = self.node.parm("extra_params_json")
        for token in ("NaN", "Infinity", "-Infinity", "1e999"):
            parm.set('{"x": [' + token + ']}')
            with self.assertRaisesRegex(hou.NodeError, "finite number"):
                self.mod._parse_extra_params_json(self.node)
        parm.set('{"nested": {"x":1, "x":2}}')
        with self.assertRaisesRegex(hou.NodeError, "duplicate key"):
            self.mod._parse_extra_params_json(self.node)
        parm.set('{"x": 0.125, "y":[1, true]}')
        data = self.mod._parse_extra_params_json(self.node)
        target = self.root / "params.json"
        target.write_text("{}")
        target.chmod(0o640)
        for bad in ([float("inf")], {"x": float("nan")}, {1, 2}):
            with self.assertRaisesRegex(hou.NodeError, "params.json"):
                self.mod._write_scene_json(str(target), bad)
            self.assertEqual(target.read_bytes(), b"{}")
        with patch("os.replace", side_effect=OSError("cannot replace")):
            with self.assertRaisesRegex(hou.NodeError, "cannot replace"):
                self.mod._write_scene_json(str(target), data)
        self.assertEqual(target.read_bytes(), b"{}")
        self.assertEqual(list(self.root.iterdir()), [target])
        self.mod._write_scene_json(str(target), data)
        self.assertEqual(json.loads(target.read_text()), {"x": .125, "y": [1, True]})
        self.assertEqual(target.stat().st_mode & 0o777, 0o640)

    def test_invalid_obstacle_does_not_replace_mesh(self):
        path = self.root / "obstacle.obj"
        path.write_text("saved")
        square = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
        for xyz, closed, message in ((square, False, "closed polygon"),
                                     ([(i, 0, 0) for i in range(3)], True, "zero-area"),
                                     (square[:2] + [(0, 1, float("inf"))], True, "non-finite"),
                                     (square, True, "")):
            geo = hou.Geometry()
            face = geo.createPolygon(is_closed=closed)
            for pt in geo.createPoints(xyz):
                face.addVertex(pt)
            if message:
                with self.assertRaisesRegex(hou.NodeError, message):
                    self.mod._write_sop_surface_obj(geo, str(path))
                self.assertEqual(path.read_text(), "saved")
            else:
                stats = self.mod._write_sop_surface_obj(geo, str(path))
                self.assertEqual(stats["n_tris"], 2)
                self.assertEqual(sum(s.startswith("f ") for s in path.read_text().splitlines()), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
