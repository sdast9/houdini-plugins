"""Exercise the packaged OptState controls, numerical checks and independent forward replay."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

import hou
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_fields_hda as forward
from test_fields_hda import BINARY, close, msh_parser, values, vtu_parser


def load(path):
    return json.loads(path.read_text())


def node_order(volume, points):
    xyz, keep = np.unique(volume["points"], axis=0, return_index=True)
    ref, order = np.unique(points, axis=0, return_index=True)
    np.testing.assert_array_equal(xyz, ref)
    return keep[np.argsort(order)]


class Optimization(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        forward.Fields.setUpClass()

    def setUp(self):
        forward.Fields.setUp(self)
        self.node.setParms(dict(simulation="fit_material", divisions=2))

    def launch(self, success=True, **parms):
        n = self.node
        n.setParms(parms)
        n.parm("run_background").pressButton()
        run = self.mod._run_for(n)
        self.assertIsNotNone(run, n.evalParm("fit_status"))
        try:
            code = run["popen"].wait(timeout=90)
        except subprocess.TimeoutExpired:
            self.mod.stop_run(self.kw)
            raise
        self.mod.poll_runs()
        self.output = Path(n.evalParm("working_dir")) / "output"
        self.src = self.output.parent / "input"
        self.assertEqual(int((self.output / ".polyfem_exit_status").read_text()), code)
        self.assertEqual(code == 0, success, Path(run["log"]).read_text()[-1100:])
        self.assertNotIn("time step", n.evalParm("fit_status"))
        self.assertIn("--ns", next(self.output.glob("run_polyfem.*")).read_text())
        self.assertFalse((self.output / "run-manifest.json").exists())

    def solve(self, **parms):
        self.launch(**parms)
        self.node.parm("show_results").pressButton()
        self.assertTrue(self.node.evalParm("view_results"), self.node.evalParm("result_report"))
        self.report = load(self.output / "optimization.json")
        self.history = self.report["history"]
        self.assertEqual(len(self.history), len(vtu_parser.read_pvd(str(self.output / "fields.pvd"))))
        self.assertIn("RMS error", self.node.evalParm("fit_report"))
        self.assertEqual(self.mod.show_fit_history(self.kw), self.history)
        series = self.mod._fit_plot_series(self.history, "relative_rms")
        self.assertAlmostEqual(series[-1], self.history[-1]["relative_rms"]*100.)
        self.assertIn("Iteration", self.node.evalParm("live_field"))
        self.assertIn("Displacement", self.node.evalParm("live_field"))
        print(self.node.name(), self.node.evalParm("fit_report"), flush=True)
        return self.history[-1]

    def replay(self):
        """Solve the export on the original unsplit connectivity, with strict forward validation."""
        self.node.parm("export_fit").pressButton()
        case = self.output.parent / "exports/fitted"
        source, output = case / "input", case / "output"
        self.assertTrue((source / "params.json").is_file(), self.node.evalParm("fit_export_status"))
        with (case / "history.csv").open() as f:
            history = list(csv.DictReader(f))
        self.assertEqual(len(history), len(self.history))
        self.assertEqual(float(history[-1]["E"]), self.history[-1]["E"])
        self.assertEqual(load(case / "fit.json")["final"], self.history[-1])
        self.assertNotIn("states", load(source / "params.json"))
        self.assertEqual((source / "sidesets.txt").read_bytes(), (self.src / "sidesets.txt").read_bytes())
        proc = subprocess.run([str(BINARY), "-j", "params.json", "-o", "../output/", "--max_threads", "1"],
                              cwd=source, timeout=90, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(proc.returncode, 0, proc.stdout[-1300:])
        self.assertEqual(load(output / "run-manifest.json")["completion"]["status"], "completed")
        saved = msh_parser.read_msh(str(source / "domain.msh"))
        original = self.src / "original.msh"
        initial = msh_parser.read_msh(str(original if original.exists() else self.src / "domain.msh"))
        kind = load(self.src / "fields.json")["cells"]
        cells = saved["cells"][kind]["corners"]
        np.testing.assert_array_equal(initial["cells"][kind]["corners"], cells)
        old = msh_parser.read_msh(str(self.src / "domain.msh"))["points"]
        start = vtu_parser.read_vtu(str(self.output / "opt_state_0_iter_0.vtu"))
        last = vtu_parser.read_vtu(str(self.output / f"opt_state_0_iter_{len(history)-1}.vtu"))
        ids = node_order(start, old)[:len(saved["points"])]
        close(saved["points"], last["points"][ids], 1.e-13)
        check = vtu_parser.read_vtu(str(output / "fields.vtu"))
        result = check["point_data"]["solution"][node_order(check, saved["points"])]
        close(result, last["point_data"]["solution"][ids], 1.e-10)
        print("Replayed", kind, len(cells), "original cells, max |Δu|",
              np.max(np.abs(result-last["point_data"]["solution"][ids])), flush=True)
        return saved["points"], result

    def test_setup_and_options(self):
        n = self.node
        for sim in ("fit_material", "fit_shape"):
            n.setParms(dict(simulation=sim, boundary_setup="example"))
            n.updateParmStates()
            self.assertFalse(n.parm("fit_nu").isHidden())
            self.assertEqual(n.parm("move_axis").isHidden(), sim == "fit_material")
            self.assertEqual(n.parm("fit_E").isHidden(), sim == "fit_shape")
            for name in ("gradients", "rhs", "tend", "initial_velocity", "order", "left"):
                self.assertTrue(n.parmTuple(name)[0].isHidden(), name)
            n.parm("check_setup").pressButton()
            self.assertIn("Subdivided", n.evalParm("setup_report"))
            plan = self.mod.build_problem(n)
            self.assertEqual(plan["fit"]["subdivided"], 4)
            self.assertEqual(len(plan["mesh"]["cells"]), 48+3*4)
            self.assertTrue(np.all(self.mod._fit_determinants(plan["mesh"]["points"], plan["mesh"]["cells"]) > 0))
            self.assertEqual(n.node("BOUNDARIES").geometry().attribValue("domain_cells"), 48)
            n.parm("edit_boundaries").pressButton()
            self.assertEqual(n.evalParm("fit_bc1"), "fixed")
            self.assertEqual(n.evalParm("fit_bc2"), "traction")
            self.assertTrue(n.evalParm("measure2"))
            custom = self.mod.build_problem(n)
            self.assertEqual(plan["data"], custom["data"])
            self.assertEqual(plan["state"], custom["state"])
            np.testing.assert_array_equal(plan["ids"], custom["ids"])
        self.assertFalse((self.root / "polyfem").exists())
        n.setParms(dict(simulation="laplace", boundary_setup="example"))
        n.updateParmStates()
        self.assertTrue(n.parm("fit_axis").isHidden())
        self.assertFalse(n.parm("gradients").isHidden())
        params = self.mod.write_params_only(self.kw)
        self.assertNotIn("--ns", self.mod._launch_command(n, params)[1])
        self.assertNotIn("states", load(Path(params)))

    def test_material_3d_interaction_export_and_reload(self):
        n = self.node
        n.setParms(dict(divisions=4))
        n.parm("write_inputs").pressButton()
        folder = Path(n.evalParm("working_dir"))
        self.assertFalse(any((folder / "output").iterdir()))
        self.assertEqual(load(folder / "input/state.json")["materials"]["E"], 60.)
        end = self.solve()
        self.assertEqual(folder, self.output.parent)
        self.assertEqual(self.history[0]["E"], 60.)
        self.assertAlmostEqual(self.report["linear_estimate"], 100., places=8)
        self.assertAlmostEqual(end["E"], 100., delta=1.e-5)
        self.assertLess(end["rms"], 1.e-9)
        n.setParms(dict(component="x", result_field="solution", show_vectors=1, frame_mode="step", result_step=0))
        n.updateParmStates()
        self.assertFalse(n.parm("component").isHidden())
        geo = n.node("FIELD_RESULTS").geometry()
        self.assertEqual(geo.attribValue("fit_iteration"), 0)
        self.assertEqual(geo.attribValue("fit_E"), 60.)
        self.assertIsNone(geo.findGlobalAttrib("time"))
        self.assertEqual(n.displayNode().geometry().attribValue("arrow_field"), "solution")
        csv_path = self.mod.export_samples(self.kw)
        with open(csv_path) as f:
            row = next(csv.DictReader(f))
        self.assertNotIn("time", row)
        self.assertEqual(float(row["E"]), 60.)
        self.assertEqual(int(row["iteration"]), 0)
        # Save Fitted Model always uses the final iterate, even on the seed frame.
        xyz, u = self.replay()
        close(u[:, 0], xyz[:, 0]*.01, 1.e-9)
        close(u[:, 1:], 0.)
        self.assertTrue(Path(self.mod.export_fit(self.kw)).is_relative_to(folder / "exports/fitted_2"))
        n.setParms(dict(frame_mode="playbar", start_frame=3, show_vectors=0))
        hou.setFrame(3+end["iteration"])
        self.assertAlmostEqual(n.node("FIELD_RESULTS").geometry().attribValue("fit_E"), 100., delta=1.e-5)
        n.setParms(dict(fit_E=90., fit_target=.013, simulation="stokes"))
        self.assertTrue(self.mod.view_results(self.kw))
        self.assertEqual(n.evalParm("result_mode"), "fit_material")
        self.assertIn("Target 0.01\n", n.evalParm("fit_report"))
        reader = forward.Fields.reader(self, "solution")
        saved = (n.path(), reader.path())
        scene = self.root / "optimization.hipnc"
        hou.hipFile.save(str(scene))
        moved = self.root / "moved project"
        moved.mkdir()
        shutil.copy2(scene, moved)
        shutil.copytree(folder, moved / folder.relative_to(self.root))
        hou.hipFile.load(str(moved / scene.name), suppress_save_prompt=True)
        obj, reader = map(hou.node, saved)
        self.assertTrue(obj.hdaModule().view_results(dict(node=obj)))
        self.assertTrue(Path(reader.evalParm("PVD_file")).is_relative_to(moved))
        self.assertIn("Linear check", obj.evalParm("fit_report"))

    def test_nonuniform_fit_matches_unsplit_linear_solution(self):
        for kind, n, expected in (("cube", 2, 92.92503156), ("square", 3, 97.82509776)):
            with self.subTest(kind=kind):
                end = self.solve(mesh_source=kind, divisions=n, fit_nu=.3, fit_E=150.)
                self.assertAlmostEqual(end["E"], expected, delta=2.e-5)
                self.assertAlmostEqual(end["E"], self.report["linear_estimate"], delta=2.e-5)
                self.assertLess(end["rms"], self.history[0]["rms"])
                self.assertGreater(end["relative_rms"], .01)
                self.replay()

    def test_shape_extension_and_contraction(self):
        for kind, target in (("cube", .011), ("square", .009)):
            with self.subTest(kind=kind):
                end = self.solve(mesh_source=kind, divisions=4, simulation="fit_shape", shape_target=target)
                self.assertAlmostEqual(end["mean"], target, delta=1.e-8)
                self.assertGreater(end["min_volume_ratio"], 0.)
                self.assertLess(end["relative_rms"], 1.e-5)
                self.assertIsNone(self.report["linear_estimate"])
                xyz, u = self.replay()
                close(xyz[:, 0].max(), 100.*target, 1.e-5)
                close(u[:, 0], .01*xyz[:, 0], 1.e-8)
                self.assertIn("shape_change", self.mod.result_menu(self.kw))
                self.node.setParms(dict(result_field="shape_change", component="x"))
                change = self.node.node("FIELD_RESULTS").geometry()
                self.assertAlmostEqual(float(np.abs(values(change, "shape_change")[:, 0]).max()), .1, delta=1.e-5)
                self.assertIn("Rest shape change X", self.node.evalParm("live_field"))
                self.node.setParms(dict(deform=1, deform_scale=10.))
                g = self.node.node("FIELD_RESULTS").geometry()
                self.assertAlmostEqual(g.boundingBox().maxvec()[0], 110.*target, delta=1.e-5)
                self.node.setParms(dict(deform=0, component="auto"))
                self.assertAlmostEqual(self.node.node("FIELD_RESULTS").geometry().boundingBox().maxvec()[0],
                                       100.*target, delta=1.e-5)

    def test_shape_nonuniform_target_and_original_connectivity(self):
        # An unweighted split can collapse a child during this extension.
        end = self.solve(simulation="fit_shape", divisions=4, fit_nu=.3, shape_target=.011)
        self.assertGreater(end["min_volume_ratio"], .5)
        self.assertLess(end["rms"], 1.e-8)
        self.assertGreater(end["max_coordinate"] - end["min_coordinate"], .05)
        xyz, u = self.replay()
        reference = msh_parser.read_msh(str(self.src / "original.msh"))["points"]
        moving = reference[:, 0] == 1.
        np.testing.assert_array_equal(reference[~moving], xyz[~moving])
        np.testing.assert_array_equal(reference[:, 1:], xyz[:, 1:])
        close(u[moving, 0], .011, 1.e-7)

    def test_sop_custom_measurement_and_signed_load(self):
        source = hou.node("/obj").createNode("geo").createNode("python")
        source.parm("python").set("""
geo = hou.pwd().geometry()
p = geo.createPoints(((0,0,0),(1,0,0),(1,2,0),(0,2,0),(.5,1,0)))
geo.createPolygons(((0,1,4),(1,2,4),(2,3,4),(3,0,4)))
geo.createPointGroup("base").add((p[0],p[1]))
""")
        n = self.node
        n.setParms(dict(mesh_source="sop", source_sop=n.relativePathTo(source),
                        boundary_setup="custom", sidesets=3, fit_axis="y", fit_target=-.04))
        n.setParms(dict(region1="group", group1="base", fit_bc1="fixed", enabled2=0,
                        region3="ymax", fit_bc3="traction", measure3=1))
        n.parmTuple("traction3").set((0., -2., 0.))
        end = self.solve()
        self.assertFalse((self.src / "original.msh").exists())
        self.assertEqual(load(self.src / "params.json")["functionals"][0]["surface_selection"], [3])
        self.assertAlmostEqual(end["E"], 100., delta=1.e-5)
        xyz, u = self.replay()
        close(u[:, 1], -.02*xyz[:, 1], 1.e-8)
        self.assertEqual(len(source.geometry().points()), 5)

    def test_zero_iteration_and_new_folder(self):
        end = self.solve(fit_E=100., write_log=0)
        self.assertEqual(end["iteration"], 0)
        original = self.output / "variables.txt"
        before = original.read_bytes()
        self.solve(fit_E=60., fit_target=.02)
        self.assertAlmostEqual(self.history[-1]["E"], 50., delta=1.e-5)
        self.assertEqual(self.output.parent.name, original.parent.parent.name + "_run2")
        self.assertEqual(original.read_bytes(), before)

    def test_measured_vectors_recover_reference_modulus(self):
        n = self.node
        for dim in (2, 3):
            with self.subTest(dim=dim):
                n.setParms(dict(mesh_source="square" if dim == 2 else "cube", fit_nu=.3,
                                measure_source="surface", fit_E=60.))
                # Independent forward solve on the unmodified input at known E.
                plan = self.mod.build_problem(n)
                src = self.root / f"source-{dim}" / "input"
                src.mkdir(parents=True)
                (src.parent / "output").mkdir()
                self.mod.write_domain(plan["original"], src, plan["ids"])
                state = plan["state"]
                state["materials"]["E"] = 125.
                state["output"]["paraview"]["file_name"] = "../output/known.pvd"
                (src / "known.json").write_text(json.dumps(state))
                proc = subprocess.run([str(BINARY), "-j", "known.json", "--max_threads", "1"],
                                      cwd=src, timeout=90, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                self.assertEqual(proc.returncode, 0, proc.stdout[-1000:])
                ref = vtu_parser.read_vtu(str(src.parent / "output/known.vtu"))
                xyz = plan["original"]["points"]
                truth = ref["point_data"]["solution"][node_order(ref, xyz)]
                n.parm("measure_source").set("points")
                n.updateParmStates()
                self.assertTrue(n.parm("fit_axis").isHidden())
                self.assertFalse(n.parm("make_measurements").isHidden())
                n.parm("make_measurements").pressButton()
                path = Path(n.evalParm("measurement_csv"))
                with path.open() as h:
                    table = list(csv.reader(h))
                self.assertEqual(table[0], "point,x,y,z,ux,uy,uz".split(","))
                self.assertEqual(len(table), len(xyz)+1)
                selected = np.flatnonzero(xyz[:, 0] > 0)[::2]
                for i in selected:
                    table[i+1][4:4+dim] = list(truth[i, :dim])
                with path.open("w", newline="") as h:
                    csv.writer(h).writerows([table[0], *reversed(table[1:])])
                end = self.solve()
                self.assertAlmostEqual(end["E"], 125., delta=1.e-5)
                self.assertAlmostEqual(self.report["linear_estimate"], 125., delta=1.e-8)
                self.assertLess(end["peak_error"], 1.e-9)
                self.assertIn(f"{len(selected)} points", n.evalParm("fit_report"))
                self.assertEqual(load(self.src / "params.json")["functionals"][0]["type"], "node-target")
                self.assertEqual(load(self.src / "fields.json")["fit"]["subdivided"], 0)
                # The stored measurements are independent of the live source CSV.
                path.write_text("different input\n")
                self.assertTrue(self.mod.view_results(self.kw))
                _, u = self.replay()
                close(u, truth, 1.e-9)
                target = self.src / "target.txt"
                target.write_bytes(target.read_bytes()+b"\n")
                self.assertFalse(self.mod.view_results(self.kw))

    def test_measurement_validation(self):
        n = self.node
        n.setParms(dict(measure_source="points", mesh_source="square"))
        path = Path(self.mod.measurement_template(self.kw))
        second = Path(self.mod.measurement_template(self.kw))
        self.assertNotEqual(path, second)
        head = path.read_text().splitlines()[0] + "\n"
        for data, msg in (("", "Fill in"), ("0,0,0,0,.1,0,0", "fixed support"),
                          ("8,1,0,0,.01,0,", "does not match"), ("8,1,1,0,0,0,", "nonzero"),
                          ("8,1,1,0,1,,", "complete"), ("8,1,1,0,1,0,1", "zero Z"),
                          ("8,1,1,0,nan,0,", "finite"), ("12,0,0,0,1,1,", "valid zero-based"),
                          ("8,1,1,0,.01,0,\n8,1,1,0,.02,0,", "repeats point")):
            with self.subTest(msg=msg):
                second.write_text(head+data+"\n")
                with self.assertRaisesRegex(hou.NodeError, msg):
                    self.mod.build_problem(n)
        second.write_text(head+"8,1,1,0,.01,0,\n")
        self.assertAlmostEqual(self.solve()["E"], 100., delta=1.e-5)

    def test_nonzero_exit_rejected_even_with_iterates(self):
        self.launch(success=False, fit_iterations=1)
        self.assertTrue((self.output / "variables.txt").is_file())
        self.assertTrue((self.output / "opt_state_0_iter_0.vtu").is_file())
        self.assertIn("Failed", self.node.evalParm("fit_status"))
        self.assertFalse(self.mod.view_results(self.kw))
        self.assertIn("successful optimizer exit", self.node.evalParm("result_report"))
        self.assertIsNone(self.mod.open_read_pvd(self.kw))
        self.assertIsNone(self.mod.export_fit(self.kw))
        self.assertFalse((self.output / "fields.pvd").exists())
        self.assertFalse((self.output.parent / "exports").exists())

    def test_inputs_iterations_and_receipts(self):
        self.launch()
        status = self.output / ".polyfem_exit_status"
        variables = self.output / "variables.txt"
        original = variables.read_text()
        for path, content in ((status, ""), (variables, original.replace("1:", "9:", 1)),
                              (variables, original.replace("0: 0", "0: nan", 1)),
                              (variables, original.rsplit("\n", 2)[0]+"\n")):
            with self.subTest(path=path.name, size=len(content)):
                before = path.read_bytes()
                path.write_text(content)
                self.assertFalse(self.mod.view_results(self.kw))
                self.assertFalse((self.output / "optimization.json").exists())
                path.write_bytes(before)
        self.assertTrue(self.mod.view_results(self.kw))
        for path in (self.src / "state.json", self.src / "params.json", self.src / "domain.msh",
                     self.src / "original.msh", self.src / "sidesets.txt", self.src / "fields.json",
                     self.output / "opt_state_0_iter_1.vtm", self.output / "opt_state_0_iter_1.vtu",
                     self.output / "optimization-inputs.json", self.output / "optimization.json", variables):
            with self.subTest(path=path.name):
                before = path.read_bytes()
                path.write_bytes(before + b"\n")
                self.assertFalse(self.mod.view_results(self.kw))
                self.assertFalse(self.node.evalParm("view_results"))
                self.assertIsNone(self.mod.export_fit(self.kw))
                path.write_bytes(before)
        self.assertTrue(self.mod.view_results(self.kw))
        pvd = self.output / "fields.pvd"
        pvd.write_text(pvd.read_text().replace("iter_1.vtm", "iter_0.vtm"))
        self.assertFalse(self.mod.view_results(self.kw))

    def test_state_and_geometry_validation(self):
        n = self.node
        for key, value, msg in (("fit_nu", .5, "Poisson"), ("fit_nu", -1., "Poisson"),
                                ("fit_E", 0., "positive"), ("fit_target", 0., "nonzero")):
            with self.subTest(key=key, value=value):
                p = n.parm(key)
                before = p.eval()
                p.set(value)
                with self.assertRaisesRegex(hou.NodeError, msg):
                    self.mod.build_problem(n)
                p.set(before)
        n.setParms(dict(mesh_source="square", fit_axis="z"))
        with self.assertRaisesRegex(hou.NodeError, "X or Y"):
            self.mod.build_problem(n)
        n.parm("fit_axis").set("x")
        n.parm("edit_boundaries").pressButton()
        for parms, msg in (
                (dict(measure2=0), "exactly one"),
                (dict(measure2=1, fit_bc2="fixed"), "both fixed"),
                (dict(fit_bc2="traction", fit_bc1="free"), "fixed sideset"),
                (dict(fit_bc1="fixed", region2="ymax", simulation="fit_shape"), "shares points")):
            n.setParms(parms)
            with self.assertRaisesRegex(hou.NodeError, msg):
                self.mod.build_problem(n)
        n.parm("region2").set("xmax")
        for traction, msg in (((0., 0., 0.), "nonzero"), ((1., 0., .1), "zero Z")):
            n.parmTuple("traction2").set(traction)
            with self.assertRaisesRegex(hou.NodeError, msg):
                self.mod.build_problem(n)
        for dimension in (2, 3):
            path = self.root / f"unsupported-{dimension}.msh"
            forward.grid(path, dimension)
            n.setParms(dict(mesh_source="msh", msh_file=str(path), boundary_setup="example"))
            with self.assertRaisesRegex(hou.NodeError, "triangles or tetrahedra"):
                self.mod.build_problem(n)
        self.assertFalse((self.root / "polyfem").exists())

    def test_stop_does_not_publish_a_partial_fit(self):
        if os.name == "nt":
            self.skipTest("This test exercises POSIX session shutdown.")
        n = self.node
        n.setParms(dict(simulation="fit_shape", divisions=7))
        run = self.mod.launch_field_background(self.kw)
        self.assertTrue(run)
        try:
            deadline = time.monotonic() + 25.
            log = Path(run["log"])
            while not log.exists() and time.monotonic() < deadline and run["popen"].poll() is None:
                time.sleep(.01)
            self.assertIsNotNone(self.mod.active_run(n))
            self.assertTrue(self.mod.stop_run(self.kw))
            run["popen"].wait(timeout=20)
            self.mod.poll_runs()
            self.assertTrue(run.get("stop_requested"))
            self.assertFalse(self.mod.view_results(self.kw))
            self.assertFalse((Path(run["output"]) / "fields.pvd").exists())
        finally:
            if run["popen"].poll() is None:
                self.mod.stop_run(self.kw)
                run["popen"].wait(timeout=20)

    def test_build_capability_checked_before_dispatch(self):
        absent = {"build": {"options": {"POLYFEM_WITH_OPTIMIZATION": "OFF"}}}
        for stdout in (b"{}", json.dumps(absent).encode(), b"unrecognized option"):
            with self.subTest(stdout=stdout), patch.object(subprocess, "run") as command:
                command.return_value.stdout = stdout
                self.node.parm("run_background").pressButton()
                self.assertEqual(command.call_count, 1)
                self.assertIn("--build_info", command.call_args.args[0])
                self.assertIn("POLYFEM_WITH_OPTIMIZATION", self.node.evalParm("fit_status"))
                self.assertFalse((self.root / "polyfem").exists())

    @unittest.skipIf(os.name == "nt", "POSIX terminal script")
    def test_terminal_script_quoted_and_recorded(self):
        node, mod = self.node, self.mod
        node.parm("working_dir").set(str(self.root / "sim's example"))
        # Run the generated script directly instead of opening a GUI terminal.
        saved = mod.terminal_command
        try:
            mod.terminal_command = lambda script: [script]
            node.parm("run_terminal").pressButton()
        finally:
            mod.terminal_command = saved
        run = mod._run_for(node)
        self.assertIsNotNone(run)
        self.assertIsNone(run["popen"])
        end = time.monotonic() + 45
        while time.monotonic() < end and mod._finished(run) is None:
            time.sleep(.05)
        mod.poll_runs()
        self.assertEqual(run["result"], (0, None))
        self.assertTrue(mod.view_results(self.kw))
        self.assertIn("Linear check 100", node.evalParm("fit_report"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
