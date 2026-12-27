"""Real HDA, rigid contact, blind inverse recovery and negative controls for spherical indentation."""
from pathlib import Path
import copy
import json
import math
import os
import sys
import tempfile
import unittest

import hou
import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE/"src"))
from inverse import runtime_manifest

ASSET = BASE/"object_stevenabramowitch.dev.PolyFEMInverse.1.0.hdanc"
BINARY = Path(os.environ.get("POLYFEM_BIN", BASE.parent/"polyfem/build/PolyFEM_bin")).resolve()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def oracle(depth):
    """One free apex centered below a pole. Distances in mm and modulus in kPa."""
    # Height 1, base area 2, E=100, nu=1/4. K = (lambda+2 mu)*V/H^2 = 80.
    # With the unweighted classical barrier there are three tissue faces against
    # the pole, four probe faces against the apex, and 3 x 4 edge pairs.
    h = .05
    if depth <= -h:
        return -depth, 0.
    lo, hi = 0., h
    for _ in range(70):
        g = .5*(lo+hi)
        s, a = g*g, h*h
        force = 19.*(6400./h)*2*g*(2*(s-a)*math.log(s/a)+(s-a)**2/s)
        if force > 80.*(depth+g):
            lo = g
        else:
            hi = g
    return g, .001*80.*(depth+g)


def pyramid(depth=.12):
    spec = dict(schema=1, units=dict(length="mm", stress="kPa", force="N"),
                settings=dict(mode="forward", load_steps=4),
                materials=[dict(name="core", law="linear", E=100., nu=.25)],
                cases=[dict(name="indent", kind="indentation", value=depth, region="skin", support="zmin",
                            radius=1., dhat=.05, clearance=.12, segments=8, barrier_mpa=6.4,
                            placement="axis", target=[0., 0., 1.], axis=[0., 0., 1.])],
                channels=[dict(name="cell", rows=[dict(case="indent", probe_force=0., probe_fz=0.)])])
    arrays = dict(points=np.array([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.], [0., 0., 1.]]),
                  cells=np.array([[0, 1, 2, 3]]))
    return spec, arrays


class Contact(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert BINARY.is_file(), BINARY
        hou.hda.installFile(str(ASSET), oplibraries_file=None, force_use_assets=True)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="inverse_indentation_")
        self.root = Path(self.tmp.name)
        self.node = hou.node("/obj").createNode(runtime_manifest.TYPE_NAME, "contact", exact_type_name=True)
        self.node.setParms(dict(polyfem_bin=str(BINARY), working_dir=str(self.root)))
        self.m = self.node.hdaModule()
        self.assertEqual(Path(self.node.type().definition().libraryFilePath()), ASSET)

    def tearDown(self):
        self.node.destroy()
        self.tmp.cleanup()

    def solve(self, study, name, **kw):
        return self.m.ib_solve(study, study.cases[0], study.parameters.initial, self.root/name, BINARY, **kw)

    def geo(self, name):
        sop = self.node.node(name)
        sop.cook(force=True)
        self.assertFalse(sop.errors(), sop.errors())
        return sop.geometry()

    def test_exact_contact_equilibrium_units_and_open_gap(self):
        m = self.m
        s = m.IBStudy(*pyramid())
        state = self.solve(s, "oracle", preview=True)
        self.assertEqual([v[0] for v in state["preview_path"]], list(range(4)))
        self.assertEqual(len(state["increments"]), 5)
        for j, step in enumerate(state["increments"]):
            depth = -.12+j*.06
            g, f = oracle(depth)
            self.assertAlmostEqual(step["depth"], depth, places=10)
            self.assertAlmostEqual(step["gap"], g, delta=2.e-7)
            self.assertAlmostEqual(step["compression"], f, delta=2.e-8)
            self.assertLess(step["force_balance"], 1.e-5)
            self.assertLess(step["pair_balance"], 1.e-9)
            self.assertLess(step["moment_balance"], 1.e-9)
            self.assertEqual(step["active_probe_nodes"], int(j >= 2))
        g, f = oracle(.12)
        np.testing.assert_allclose(state["u"][3], [0., 0., -.12-g], atol=2.e-7)
        np.testing.assert_allclose(state["contact_force"].sum(axis=0), [0., 0., -f], atol=2.e-8)
        np.testing.assert_allclose(state["reaction"].sum(axis=0), [0., 0., f], atol=2.e-8)
        self.assertEqual(len(s.operators["indent"]), 2)
        prediction = np.empty(2)
        s.predictions(s.cases[0], state, prediction, False)
        np.testing.assert_allclose(prediction, [f, f], atol=2.e-8)
        air = self.solve(m.IBStudy(*pyramid(-.08)), "open")
        self.assertEqual(air["contact"]["compression"], 0.)
        self.assertFalse(np.any(air["u"]))
        self.assertNotIn("preview_path", air)

    def test_si_split_and_area_weighted_equilibria(self):
        m = self.m
        for law in ("classic", "convergent"):
            forces = []
            for si in (False, True):
                spec, arrays = pyramid()
                row = spec["cases"][0]
                row["formulation"] = law
                if si:
                    arrays["points"] *= .001
                    row.update(radius=.001, clearance=.00012, dhat=.00005, value=.00012, target=[0.,0.,.001])
                    spec["materials"][0]["E"] = 100000.
                    spec["units"].update(length="m", stress="Pa", force="mN")
                folder = law+str(int(si))
                state = self.solve(m.IBStudy(spec, arrays), folder)
                j = read(self.root/folder/"input"/"params.json")
                self.assertEqual(j["contact"]["use_convergent_formulation"], law == "convergent")
                self.assertEqual(j["contact"]["use_area_weighting"], law == "convergent")
                self.assertEqual(j["contact"]["use_improved_max_operator"], law == "convergent")
                self.assertEqual(j["contact"]["friction_coefficient"], 0.)
                axial = state["contact"]["compression"]/(1000 if si else 1)
                self.assertGreater(axial, 0.)
                forces.append(axial)
            np.testing.assert_allclose(forces[0], forces[1], rtol=1.e-5)

    def test_geometry_and_output_corruption(self):
        m = self.m
        study = m.IBStudy(*pyramid())
        case, folder = study.cases[0], self.root/"fields"
        state = self.solve(study, "fields")
        p = case.probe
        self.assertEqual(len(p.faces), 8*8*8)
        self.assertTrue((p.heights > 0.).all())
        data = m.read_vtu(str(folder/"output"/"solution.vtu"))
        tool = data["cells"]["tri"][0, 0]
        for change in ("contact_forces", "solution", "tri", "points", "elastic_forces", "empty", "out_of_range"):
            raw = copy.deepcopy(data)
            if change == "tri":
                raw["cells"]["tri"][0] = raw["cells"]["tri"][1]
            elif change == "empty":
                raw["cells"]["tet"] = raw["cells"]["tet"][:0]
            elif change == "out_of_range":
                raw["cells"]["tri"][0,0] = len(raw["points"])
            elif change == "contact_forces":
                del raw["point_data"][change]
            elif change == "points":
                raw[change][tool, 1] += .03
            else:
                raw["point_data"][change][tool, 0] += .1
            with self.subTest(change=change), self.assertRaises(m.IBSolveError):
                p.split(raw, state["probe_move"])
        tissue, probe = [state[k]/study.units.force for k in ("contact_force", "tool_force")]
        for a, b in ((-tissue, probe), (tissue*0., probe*0.), (-tissue, -probe),
                     (tissue, np.roll(probe, 1, axis=0))):
            with self.assertRaises(m.IBSolveError):
                p.verify(case, state["probe_move"], state["u"], a, b, 1.e-5)
        with self.assertRaises(m.IBSolveError):
            p.verify(case, state["probe_move"], state["u"]*0., tissue, probe, 1.e-5)
        # Nearest point lies in a triangle interior. Vertex-only clearance would be positive.
        sheet = np.array([[[-4.,-3.,0.],[4.,-3.,0.],[0.,6.,0.]]])
        gap, smooth = m.ib_probe_gap(sheet, p, np.array([0.,0.,1.007]))
        np.testing.assert_allclose([gap, smooth], [.007,.007], atol=1.e-10)
        with self.assertRaises(m.IBSolveError):
            m.ib_probe_gap(sheet, p, np.array([0.,0.,.999]))
        first = np.array([[[-1.,0.,0.],[1.,0.,0.],[0.,0.,-1.]]])
        second = np.array([[[0.,-1.,.1],[0.,1.,.1],[0.,0.,1.]]])
        self.assertAlmostEqual(m.ib_separation(first, second), .1, places=10)

    def test_blind_fit_against_independent_load_cell_values(self):
        m = self.m
        spec, arrays = pyramid(.06)
        spec["materials"][0]["E"] = 62.
        spec["settings"].update(mode="fit", load_steps=2, limit=40)
        spec["variables"] = [dict(target="core.E", min=40., max=150.)]
        spec["cases"].append(dict(spec["cases"][0], name="unseen", value=.12, role="check"))
        rows = [dict(case=c["name"], probe_force=oracle(c["value"])[1]*1000., unit="mN", sigma=.05)
                for c in spec["cases"]]
        spec["channels"][0]["rows"] = rows
        study = m.IBStudy(spec, arrays)
        self.assertEqual([c.name for c in study.training], ["indent"])
        runner = self.root/"blind"
        m.ib_snapshot(runner, spec, arrays, BINARY, *m.ib_sections(self.node))
        self.assertEqual(m.ib_worker(runner, BINARY), 0, read(runner/"status.json"))
        data = read(runner/"results.json")
        self.assertAlmostEqual(data["values"]["core.E"], 100., delta=.01)
        self.assertLess(data["check_rms"], .01)
        self.assertEqual(data["diagnosis"]["rank"], 1)
        self.assertEqual(data["cases"][1]["role"], "check")
        self.assertEqual(data["training_count"], 1)
        self.assertTrue((runner/"indentation.csv").is_file())
        self.assertTrue((runner/"best/case_002/output/load_path.pvd").is_file())

    def test_rotated_tissue_with_simultaneous_follower_pressure(self):
        m = self.m
        responses = []
        for angle in (0., 32.):
            a = math.radians(angle)
            co, si = math.cos(a), math.sin(a)
            R = np.array([[co, 0., si], [0., 1., 0.], [-si, 0., co]])
            arrays = m.ib_pad(4, 10.)
            ref = m.IBMesh(arrays)
            top, base, side = (ref.select(r, True) for r in ("zmax", "zmin", "xmin"))
            arrays.update(skin=ref.facets[np.r_[top, base, side]],
                          tags=np.repeat([1, 2, 3], [len(top), len(base), len(side)]),
                          points=arrays["points"]@R.T)
            spec = dict(schema=1, units=dict(length="mm", stress="kPa", force="N"),
                        settings=dict(mode="forward", load_steps=3, threads=2),
                        materials=[dict(name="pad", law="hgo", E=80., nu=.35, k1=150., k2=4.,
                                        pair=True, angle=29., base=R[:,0].tolist(), axis=R[:,2].tolist())],
                        cases=[dict(name="press", kind="indentation", value=.6, radius=6., region="tag:1",
                                    support="tag:2", dhat=.04, clearance=.08, segments=16, barrier_mpa=6.4,
                                    extra=[dict(kind="pressure", region="tag:3", value=1.)])],
                        channels=[dict(name="tool", rows=[dict(case="press", probe_force=0., probe_fx=0.,
                                                               probe_fy=0., probe_fz=0.)])])
            study = m.IBStudy(spec, arrays)
            out = self.solve(study, "mixed"+str(int(angle)))
            # Independently integrate 1 kPa over the current left face, directed inward.
            x = arrays["points"]+out["u"]
            v, w, y = np.moveaxis(x[ref.facets[side]], 1, 0)
            area = np.cross(w-v, y-v)*.5
            area[(area@R[:,0]) < 0.] *= -1.
            push = .001*area.sum(0)
            self.assertGreater(push@R[:,0], .05)
            cell = out["probe_force"]
            np.testing.assert_allclose(out["reaction"].sum(0)+push, cell, atol=1.e-7)
            prediction = np.empty(4)
            study.predictions(study.cases[0], out, prediction, False)
            np.testing.assert_allclose(prediction, [cell@R[:,2], *cell], atol=1.e-7)
            self.assertGreater(prediction[0], .7)
            responses.append(R.T@cell)
        np.testing.assert_allclose(*responses, atol=2.e-6)

    def test_probe_preset_measurements_series_and_old_controls(self):
        m, n = self.m, self.node
        s = m.ib_example(n, "indentation")
        self.assertIsNotNone(s, n.evalParm("setup_report"))
        self.assertEqual(s.spec["synthetic_source"], "Spherical indentation")
        self.assertEqual((s.fit.sum(), (~s.fit).sum()), (10, 5))
        self.assertEqual(s.parameters.names, ["pad.E", "pad.angle"])
        self.assertEqual(s.probe_checks, ("resolution", "distance", "stiffness", "increments"))
        self.assertEqual(len(self.geo("INDENTER").prims()), 2048)
        self.assertEqual(len(self.geo("output").prims()), 160)
        self.assertGreater(len(self.geo("VIEWPORT").prims()), 2048)
        n.parm("show_probe").set(0)
        self.assertLess(len(self.geo("VIEWPORT").prims()), 2048)
        templates = Path(m.ib_templates(dict(node=n)))
        n.setParms(dict(experiments=1, case_source1="csv", case_file1=str(templates/"indentation_depths.csv"),
                        data_source1="csv", data_file1=str(templates/"indenter_force.csv"),
                        data_source2="csv", data_file2=str(templates/"indentation_front.csv"),
                        data_source3="csv", data_file3=str(templates/"indentation_side.csv")))
        expanded = m.IBStudy(*m.IBCapture(n).collect())
        self.assertEqual([c.name for c in expanded.cases], ["light","firm","predict"])
        self.assertNotIn("synthetic_source", expanded.spec)
        np.testing.assert_allclose(expanded.y, s.y)
        np.testing.assert_allclose(expanded.sd, s.sd)
        np.testing.assert_array_equal(expanded.fit, s.fit)
        n.setParms(dict(data_use2=0, data_use3=0, data_source1="single", data_case1="firm",
                        data_probe_component1="axial", data_value1=1.4))
        one = m.IBStudy(*m.IBCapture(n).collect())
        self.assertEqual(len(one.rows), 1)
        self.assertEqual(one.rows[0]["component"], "axial")
        self.assertEqual(len(one.training), 1)
        self.assertEqual(one.training[0].name, "firm")
        n.setParms(dict(data_probe_component1="x"))
        world = m.IBStudy(*m.IBCapture(n).collect())
        self.assertEqual(world.rows[0]["component"], "x")
        legacy = m.ib_example(n, "grip")
        self.assertNotIn("angle_check", legacy.spec["settings"])
        self.assertNotIn("probe_check", legacy.spec["settings"])
        self.assertNotIn("clearance", legacy.spec["cases"][0])
        self.assertEqual(len(self.geo("INDENTER").points()), 0)
        self.assertEqual(legacy.settings["load_steps"], 1)

    def test_replay_and_ambiguity_check_in_houdini(self):
        n, m = self.node, self.m
        m.ib_example(n, "indentation")
        n.setParms(dict(mode="forward", material_E1=80., material_angle1=29., refine="off",
                        probe_check="increments", threads=2, experiments=1, channels=2))
        # Keep the packaged first load and two instrument readings, without the other cases.
        for i in (1,2):
            p = n.parm("data_table"+str(i))
            p.set("\n".join(p.unexpandedString().splitlines()[:2]))
        spec, arrays = m.IBCapture(n).collect()
        folder = self.root/"forward"
        m.ib_snapshot(folder, spec, arrays, BINARY, *m.ib_sections(n))
        self.assertEqual(m.ib_worker(folder, BINARY), 0, read(folder/"status.json"))
        result = read(folder/"results.json")
        self.assertEqual(result["calls"], 3)
        self.assertLess(result["fit_rms"], .01)
        alt = result["angle_check"]
        self.assertEqual(alt["alternative"], 61.)
        self.assertLess(alt["groups"][0]["normalized_rms"], 1.e-4)
        self.assertGreater(alt["groups"][1]["normalized_rms"], 10.)
        self.assertLess(result["probe_checks"][0]["peak_sigma"], .01)
        for name in ("angle_check.csv", "probe_checks.csv", "probe_measurements.csv", "indentation.csv",
                     "increments.csv"):
            self.assertEqual(m.ib_file_sha(folder/name), result["exports"][name])
        n.parm("run_path").set(str(folder))
        self.assertTrue(m.ib_open(dict(node=n)), n.evalParm("setup_report"))
        g, tip = self.geo("output"), self.geo("INDENTER")
        self.assertEqual(len(self.geo("MEASUREMENTS").points()), 3)
        self.assertAlmostEqual(g.attribValue("probe_depth"), .45, places=6)
        self.assertAlmostEqual(tip.attribValue("probe_compression"), .510365486, places=5)
        tissue = np.array(g.pointFloatAttribValues("contact_force")).reshape(-1,3)
        probe = np.array(tip.pointFloatAttribValues("contact_force")).reshape(-1,3)
        np.testing.assert_allclose(tissue.sum(0)+probe.sum(0), 0., atol=1.e-6)
        n.setParms(dict(color_mode="contact", cutaway=1))
        self.assertGreater(len(self.geo("VIEWPORT").prims()), 0)
        with (folder/"probe_checks.csv").open("a") as f:
            f.write(" ")
        self.assertFalse(m.ib_report_button(dict(node=n)))

    def test_invalid_or_ambiguous_inputs(self):
        m = self.m
        for update in (dict(segments=2), dict(segments=50), dict(segments=4.5),
                       dict(radius=0.), dict(clearance=.01), dict(dhat=.4,clearance=.4),
                       dict(barrier_mpa=-1.), dict(formulation="other"), dict(value=1.),
                       dict(value=-.13), dict(placement="center"), dict(target=[0.,0.,.3]),
                       dict(axis=[0.,0.,-1.]), dict(axis=[0.,0.,0.]), dict(support=""),
                       dict(extra=[dict(kind="indentation", region="skin", value=.1)])):
            spec, arrays = pyramid()
            spec["cases"][0].update(update)
            with self.subTest(update=update), self.assertRaises(m.IBInputError):
                m.IBStudy(spec, arrays)
        for changes in (dict(load_steps=1), dict(probe_check="unknown"), dict(angle_check=True)):
            spec, arrays = pyramid()
            spec["settings"].update(changes)
            with self.subTest(settings=changes), self.assertRaises(m.IBInputError):
                m.IBStudy(spec, arrays)
        spec, arrays = pyramid()
        spec["variables"] = [dict(target="indent.load", min=-.15, max=.4)]
        with self.assertRaises(m.IBInputError):
            m.IBStudy(spec, arrays)
        spec, arrays = pyramid()
        spec["channels"][0]["rows"][0].update(point=1)
        with self.assertRaises(m.IBInputError):
            m.IBStudy(spec, arrays)
        spec, _ = pyramid()
        spec["cases"][0].update(region="ymax", support="ymin")
        with self.assertRaisesRegex(m.IBInputError, "3D"):
            m.IBStudy(spec, m.ib_grid(2, 2, 1.))
        spec["cases"][0].update(kind="force")
        with self.assertRaisesRegex(m.IBInputError, "indentation"):
            m.IBStudy(spec, m.ib_grid(2, 3, 1.))


if __name__ == "__main__":
    unittest.main(verbosity=2)
