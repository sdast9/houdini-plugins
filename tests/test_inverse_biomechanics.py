"""Numerical and interaction checks against the packaged inverse biomechanics node and real PolyFEM."""
from pathlib import Path
import copy
import csv
import hashlib
import json
import os
import sys
import tempfile
import time
import unittest

import hou
import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE/"src"))
from common import section_build
from inverse import runtime_manifest

ASSET = BASE/"object_stevenabramowitch.dev.PolyFEMInverse.1.0.hdanc"
BINARY = Path(os.environ.get("POLYFEM_BIN", BASE.parent/"polyfem/build/PolyFEM_bin")).resolve()


def load(f):
    return json.loads(f.read_text(encoding="utf-8"))


def basic(rows, **settings):
    return dict(schema=1, settings=settings, materials=[dict(name="tissue", law="linear", E=100., nu=0.)],
                cases=[dict(name="pull", kind="force", region="xmax", value=5.)],
                variables=[dict(target="tissue.E", min=10., max=300.)],
                channels=[dict(name="tracks", case="pull", rows=rows)])


class Inverse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert BINARY.is_file(), BINARY
        print("PolyFEM", BINARY, hashlib.sha256(BINARY.read_bytes()).hexdigest(), flush=True)
        for file in (BASE/"object_readPVD.1.0.hdanc", ASSET):
            hou.hda.installFile(str(file), oplibraries_file=None, force_use_assets=True)

    def setUp(self):
        root = hou.node("/obj")
        self.previous = {n.sessionId() for n in root.children()}
        self.scratch = tempfile.TemporaryDirectory(prefix="polyfem_inverse_")
        self.work = Path(self.scratch.name)
        self.n = root.createNode(runtime_manifest.TYPE_NAME, "study", exact_type_name=True)
        self.n.setParms(dict(polyfem_bin=str(BINARY), working_dir=str(self.work)))
        self.kw = dict(node=self.n)
        self.m = self.n.hdaModule()
        self.m.ib_example(self.n, "grip")

    def tearDown(self):
        for p in list(self.m._IB_PROCESSES.values()):
            if p.poll() is None:
                self.m.ib_stop(self.kw)
                p.wait(timeout=20)
        for n in hou.node("/obj").children():
            if n.sessionId() not in self.previous:
                n.destroy()
        self.scratch.cleanup()

    def current(self):
        return self.m.IBStudy(*self.m.IBCapture(self.n).collect())

    def geometry(self, child):
        sop = self.n.node(child)
        sop.cook(force=True)
        self.assertFalse(sop.errors(), sop.errors())
        return sop.geometry()

    def wait(self, state="complete"):
        deadline = time.monotonic()+120
        while time.monotonic() < deadline:
            info = self.m.ib_refresh(self.kw)
            if info.get("state") not in ("starting", "running"):
                self.assertEqual(info.get("state"), state, info)
                return info
            time.sleep(.05)
        self.fail(self.n.evalParm("run_status"))

    def solve(self, study, key, values=None):
        case = study.cases[0]
        return self.m.ib_solve(study, case, values or study.parameters.initial, self.work/key, BINARY)

    def test_package_sources_and_editable_presets(self):
        m, n = self.m, self.n
        self.assertTrue(n.matchesCurrentDefinition())
        definition = n.type().definition()
        self.assertEqual(Path(definition.libraryFilePath()), ASSET)
        parts = definition.sections()
        for _, path, section in section_build.manifest_entries(runtime_manifest.PARTS):
            self.assertEqual(parts[section].contents(), (BASE/"src").joinpath(*path).read_text())
        for key, file in (("Report.html","report.html"), ("Examples.json","examples.json"), ("Help","Help")):
            self.assertEqual(parts[key].contents(), (BASE/"src/inverse"/file).read_text())
        self.assertNotIn("import hou\n", m.ib_sections(n)[0])
        for key in ("grip", "regions", "camera", "gauge", "tube", "tracking", "inclined", "mixed", "ambiguity"):
            with self.subTest(key):
                n.parm("example").set(key)
                n.parm("load_example").pressButton()
                study = self.current()
                self.assertTrue(m.ib_preview_data(self.kw))
                self.assertEqual(len(self.geometry("output").prims()), len(study.mesh.c))
                self.assertTrue(len(self.geometry("VIEWPORT").prims()))
                if key == "tube":
                    self.assertEqual((study.fit.sum(), (~study.fit).sum()), (6, 3))
                    self.assertEqual(study.parameters.names, ["wall.angle", "wall.k1"])
                    self.assertTrue(self.geometry("SETUP").findPrimAttrib("fiber2"))
                    n.parm("cutaway").set(1)
                    self.assertGreater(len(self.geometry("VIEWPORT").prims()), 0)
                    folder = Path(m.ib_write(self.kw))
                    self.assertTrue((folder/"starting/case_001/input/fibers.vtk").is_file())
                if key == "mixed":
                    self.assertEqual((study.fit.sum(), (~study.fit).sum()),(34,17))
                    self.assertEqual(len(study.noise.blocks),4)
                    self.assertEqual(len(study.mesh.c),384)
                if key == "tracking":
                    self.assertGreaterEqual(study.fit.sum(), 54)
        dest = Path(m.ib_templates(self.kw))
        self.assertGreaterEqual(len(list(dest.glob("*.csv"))), 11)

    def test_calibrated_pixels_strain_gauges_regions(self):
        m = self.m
        raw = basic([dict(i=50,j=50,frame="plane",dv=-2.5,unit_dv="px",kind="image_green",
                          euu=0,evv=5.125,unit_evv="%",euv=0),
                     dict(kind="position",component="v",value=.475,frame="plane",i=50,j=50),
                     dict(kind="displacement",component="x",value=.025),
                     dict(gauge=.05,x=.3,y=.2,z=.5,x2=.9,y2=.2,z2=.5),
                     dict(x=.31,y=.07,z=.37,ux=.0155),
                     dict(volume=1.05),dict(area=1.,region="xmax"),
                     dict(cavity_volume=1.05,region="skin"),dict(jacobian=1.05)])
        raw["frames"] = [dict(name="plane",u=[0,1,0],v=[-1,0,0],origin=[1,0,.5],spacing=[.01,.01,1])]
        study = m.IBStudy(raw,m.ib_grid(2,3))
        u = study.mesh.x*[.05,0,0]
        f = study.mesh.gradients(u)
        out = np.zeros_like(study.y)
        study.predictions(study.cases[0],dict(F=f,u=u,jacobian=np.linalg.det(f)),out,False)
        np.testing.assert_allclose(out,study.y,atol=1.e-12)
        self.assertAlmostEqual(study.units.factor("stress","mmHg"),.000133322387415)
        self.assertAlmostEqual(study.units.factor("moment","N*m"),1000.)
        self.assertAlmostEqual(study.units.factor("volume","mL"),1000.)
        self.assertAlmostEqual(study.units.factor("ratio","microstrain"),1.e-6)

    def test_rigid_rotation_shear_and_out_of_plane_projection(self):
        m = self.m
        q = np.array([[.8,0,-.6],[0,1,0],[.6,0,.8]])
        raw = basic([dict(kind="green",exx=0,exy=0,exz=0),
                     dict(frame="plane",kind="image_green",euu=-.18,evv=0)])
        raw["frames"] = [dict(name="plane")]
        s = m.IBStudy(raw,m.ib_grid(1,3))
        f = s.mesh.gradients(s.mesh.x@(q-np.eye(3)).T)
        out = np.empty_like(s.y)
        s.predictions(s.cases[0],dict(F=f),out,False)
        np.testing.assert_allclose(out,s.y,atol=1.e-12)
        for method in ("green","log","almansi"):
            np.testing.assert_allclose(m.ib_strain(f,method),0,atol=1.e-12)
        raw = basic([dict(kind="small",exy=.1),dict(kind="small",exy=.2,shear="engineering"),
                     dict(kind="green",eyy=.02),dict(kind="log",exx=0)])
        s = m.IBStudy(raw,m.ib_grid(1,2))
        f = s.mesh.gradients(np.column_stack((s.mesh.x[:,1]*.2,np.zeros((s.mesh.n,2)))))
        out = np.empty_like(s.y)
        s.predictions(s.cases[0],dict(F=f),out,False)
        np.testing.assert_allclose(out[:3],s.y[:3],atol=1.e-12)
        self.assertAlmostEqual(out[3],np.linalg.slogdet(f[0])[1]/2-m.ib_strain(f,"log")[0,1,1])

    def test_invalid_studies_fail_before_solving(self):
        m = self.m
        for wrong in (dict(x=2,y=0,z=.1,ux=.01), dict(ux=.02,sigma=0),
                      dict(ux=.04,weight=-1), dict(exx=.03,kind="image_green"),
                      dict(x=.1,y=.1,ux=.03), dict(ux="nan"), dict(ux=.01,unit="Pa"),
                      dict(ux=.04,case="missing"),dict(fx=5,region="xmax"),dict(ux=0,region="xmin"),
                      dict(point=0,ux=0),dict(pressure=1),dict(cavity_volume=1,region="xmax"),
                      dict(ux=.05,value=.05),dict(ux=.05,rho=1),dict(ux=.04,other=1)):
            with self.subTest(row=wrong),self.assertRaises(m.IBInputError):
                m.IBStudy(basic([wrong]),m.ib_grid(1,3))
        for key,value in (("support",""), ("support","xmax"), ("role","check"), ("direction",[0,0,0])):
            spec = basic([dict(ux=.03,region="xmax")])
            spec["cases"][0][key] = value
            with self.subTest(key=key),self.assertRaises(m.IBInputError):
                m.IBStudy(spec,m.ib_grid(1,3))
        for text,mapping in (("x,y\n1,2","z=-"), ("x,x\n1,2",""), ("x,y\n1","")):
            with self.assertRaises(m.IBInputError):
                m.ib_table(text,"input",mapping)

    def test_csv_gmsh_and_sop_registration(self):
        m, n = self.m, self.n
        mesh = m.IBMesh(m.ib_grid(2,3))
        mesh.write(self.work,mesh.body)
        self.assertEqual(m.ib_table('"Run, ID",extra,load\npull,tag,1', "user CSV",
                                    '"run, id=case",extra=-,load=fx'),[dict(case="pull",fx="1")])
        cases = self.work/"steps.csv"
        cases.write_text("frame,role,value,unit\npull,fit,5000,mN\ncheck,check,8,N\n")
        data = self.work/"data.tsv"
        data.write_text("\ufeffframe\tlabel\tdistance_mm\tregion\tenabled\npull\tone\t0.05\txmax\t1\n"
                        "check\ttwo\t0.08\txmax\t1\nunused\tthree\t999\txmax\t0\n",encoding="utf-8")
        n.setParms(dict(mesh_source="msh", msh_file=str(self.work/"domain.msh"), experiments=1,
                        case_source1="csv",case_file1=str(cases),case_map1="frame=case",
                        channels=1,data_source1="csv",data_file1=str(data),
                        data_map1="frame=case, label=-, distance_mm=ux"))
        self.assertEqual(m.ib_map_columns(dict(node=n,parm=n.parm("data_columns1"))),
                         ["frame","label","distance_mm","region","enabled"])
        self.assertEqual(m.ib_map_columns(dict(node=n,parm=n.parm("case_columns1"))),
                         ["frame","role","value","unit"])
        s = self.current()
        np.testing.assert_allclose(s.y,[.05,.08])
        np.testing.assert_array_equal(s.fit,[True,False])
        self.assertEqual(s.cases[0].amplitude,5.)
        p = Path(m.ib_write(self.kw))
        self.assertEqual(len(load(p/"manifest.json")["sources"]),3)
        data.write_text(data.read_text().replace("0.05","0.052"))
        with self.assertRaisesRegex(m.IBInputError, "differ"):
            m.ib_verify_inputs(n,p)

        # Both tracking and reference mesh come from independent SOPs. The data are in rest coordinates.
        m.ib_example(n,"grip")
        other = hou.node("/obj").createNode(runtime_manifest.TYPE_NAME, "reference")
        sop = other.node("SETUP")
        tracking = hou.node("/obj").createNode("geo","tracking").createNode("python","coordinates")
        tracking.parm("python").set(
            'g=hou.pwd().geometry()\ng.createPoints([(0.3,0.2,0.5),(0.7,0.2,0.5)])\n'
            'g.addAttrib(hou.attribType.Point,"disp",(0.,0.,0.))\n'
            'g.setPointFloatAttribValues("disp",[.015,0.,0.,.035,0.,0.])')
        n.setParms(dict(mesh_source="sop",source_sop=sop.path(),data_source1="sop",data_sop1=tracking.path(),
                        data_attr1="disp",case_region1="group:boundary_1",case_support1="group:boundary_2"))
        study = self.current()
        np.testing.assert_allclose(study.y[:6],[.015,0.,0.,.035,0.,0.],atol=1.e-8)
        self.assertEqual(study.mesh.n,27)
        n.setParms(dict(frames=1,data_basis1="frame",data_frame1="camera",data_unit1="px"))
        n.parmTuple("frame_spacing1").set((.1,.1,.1))
        projected = self.current()
        self.assertEqual([r["component"] for r in projected.rows[:3]],list("uvw"))
        self.assertAlmostEqual(projected.y[0],.0015)
        n.setParms(dict(data_basis1="world",data_unit1="",data_frame1="world",frames=0))
        self.assertEqual(len(study.cases[0].parts[0]["nodes"]),9)
        field = self.solve(study,"sop")
        self.assertAlmostEqual(field["u"][:,0].max(),5./60.,places=6)

    def test_load_series_drives_measured_motion_and_nodal_forces(self):
        m, n = self.m, self.n
        nodes = self.work/"readings.csv"
        steps = self.work/"loads.csv"
        steps.write_text("case,value,role\npull,1,fit\nstrong,2,check\n")
        x = m.ib_grid(2,3)["points"]
        ids = np.flatnonzero(x[:,0]==1.)
        rows = [{"point":i, "ux":.05+.03*x[i,1], "uy":0., "uz":0.} for i in ids]
        nodes.write_text(m.ib_table_text(rows))
        n.setParms(dict(experiments=1, case_source1="csv", case_kind1="tracked", case_file1=str(steps),
                        case_nodes1=str(nodes),channels=1,data_kind1="force",data_value1=6.5,material_E1=100.))
        s = self.current()
        self.assertEqual(s.cases[1].amplitude,2.)
        for i, cells in enumerate((s.mesh.arrays,m.ib_refine(s.mesh))):
            domain = m.IBStudy(s.spec,cells)
            z = self.solve(domain,"motion"+str(i))
            self.assertAlmostEqual(z["reaction"][domain.mesh.x[:,0]==0,0].sum(),-6.5,places=7)
            np.testing.assert_allclose(z["u"][ids,0],.05+.03*x[ids,1],atol=1.e-10)
        nodes.write_text(m.ib_table_text(rows[:-1]))
        with self.assertRaisesRegex(m.IBInputError,"missing"):
            self.current()
        nodes.write_text(m.ib_table_text([dict(rows[0],case="pull"),*rows[1:]]))
        with self.assertRaisesRegex(m.IBInputError,"every nodal"):
            self.current()
        nodes.write_text(m.ib_table_text([dict(point=i,fx=5./len(ids)) for i in ids]))
        n.setParms(dict(case_kind1="nodal",data_region1="xmin",data_value1=-5.))
        s = self.current()
        z = self.solve(s,"forces")
        self.assertAlmostEqual(z["reaction"][x[:,0]==0,0].sum(),-5.,places=7)

    def test_planar_thickness_and_compressive_grip(self):
        m = self.m
        spec = basic([dict(fx=10.,region="xmax"),dict(kind="nominal_stress",component="x",value=5.,region="xmax")])
        spec["units"] = {"thickness":2}
        spec["cases"][0].update(kind="displacement",value=.05)
        for d in (2,3):
            s = m.IBStudy(spec,m.ib_grid(2,d))
            result = self.solve(s,"force"+str(d))
            pred = np.empty_like(s.y)
            s.predictions(s.cases[0],result,pred,False)
            np.testing.assert_allclose(pred,[10 if d==2 else 5,5],atol=1.e-8)
        spec["cases"][0]["value"] = -.05
        spec["channels"][0]["rows"] = [dict(contact_pressure=5.,region="xmax")]
        s = m.IBStudy(spec,m.ib_grid(2,3))
        pred = np.empty_like(s.y)
        s.predictions(s.cases[0],self.solve(s,"compress"),pred,False)
        self.assertAlmostEqual(pred[0],5.,places=7)

    def test_seven_laws_and_fiber_equivalences(self):
        m = self.m
        for law in ("linear","neo","corot","mr","ogden","hgo","goh"):
            with self.subTest(law=law):
                raw = basic([],mode="forward")
                raw.update(materials=[dict(name="tissue",law=law,**{k:m._IB_DEFAULTS[k] for k in m._IB_LAWS[law][1]})],
                           channels=[],variables=[])
                raw["cases"][0]["value"] = 1.
                mesh = m.ib_grid(2,3)
                if law in ("hgo","goh"):
                    mesh["fiber_1"] = np.tile([1.,0.,0.],(len(mesh["cells"]),1))
                    raw["materials"][0].update(orientation="field",pair=True)
                s = m.IBStudy(raw,mesh)
                a = self.solve(s,law)
                self.assertGreater(a["jacobian"].min(),.95)
                self.assertAlmostEqual(a["reaction"][:,0].sum(),-1.,places=5)
                if law in ("hgo","goh"):
                    mesh["fiber_1"] *= -1
                    b = self.solve(m.IBStudy(raw,mesh),law+"_reverse")
                    np.testing.assert_allclose(a["u"],b["u"],rtol=2.e-5,atol=2.e-8)

    def test_correlated_errors_prior_and_loss(self):
        m = self.m
        raw = basic([dict(ux=v,sigma=.01,rho=.6,region="xmax") for v in (.05,.05,.08,.02)])
        raw["variables"][0].update(prior=95.,prior_sd=2.5)
        s = m.IBStudy(raw,m.ib_grid(1,3))
        self.assertEqual(s.parameters.penalty(s.parameters.initial),[2.])
        a = s.noise.transform(np.eye(4))
        np.testing.assert_allclose(a.T @ a,np.linalg.inv(.4*np.eye(4)+.6*np.ones((4,4))))
        np.testing.assert_allclose(s.noise.transform(a,inverse=True),np.eye(4),atol=1.e-13)
        raw["channels"][0]["rows"][0]["rho"] = .3
        with self.assertRaisesRegex(m.IBInputError,"same shared"):
            m.IBStudy(raw,m.ib_grid(1,3))
        raw["channels"][0]["rows"][0]["group"] = "other"
        self.assertEqual(len(m.IBStudy(raw,m.ib_grid(1,3)).noise.blocks[0][0]),3)
        for loss in ("quadratic","soft_l1","huber"):
            cost,factor = m.ib_loss(np.array([0.,1.,100.]),dict(loss=loss,threshold=2.))
            self.assertEqual(cost[0],0)
            if loss != "quadratic":
                self.assertLess(cost[-1],210)
                self.assertLess(factor[-1],.03)



    def test_pressure_displacement_and_fiber_frames(self):
        m, n = self.m, self.n
        study = m.ib_example(n,"gauge")
        a = self.solve(study,"press",{"tissue.E":100.,"tissue.nu":0.,"compress.load":5.})
        self.assertAlmostEqual(a["u"][:,0].min(),np.hypot(1.,.05)-1.-.05,places=7)
        p = np.empty_like(study.y)
        study.predictions(study.cases[0],a,p,True)
        np.testing.assert_allclose(p[study.fit],study.y[study.fit],atol=1.e-7)
        # Two different local normals rotate the same base in different planes.
        m.ib_example(n,"inclined")
        n.setParms(dict(material_orientation1="field",material_angle1=30.,material_elevation1=20.))
        for file,parm,vec in (("x.csv","material_file1",[[1.,0.,0.]]),
                              ("normal.csv","material_normal_file1",[[0.,0.,1.],[0.,1.,0.]])):
            np.savetxt(self.work/file,np.tile(vec,(48//len(vec),1)),delimiter=",")
            n.parm(parm).set(str(self.work/file))
        study = self.current()
        v, = study.materials.fiber_fields(study.parameters.initial)
        c = np.cos(np.radians(20.))
        d = np.sin(np.radians(20.))
        np.testing.assert_allclose(v[:2],[[np.sqrt(.75)*c,.5*c,d],[np.sqrt(.75)*c,d,-.5*c]],atol=1.e-12)
        arrays = m.ib_refine(study.mesh)
        refined = m.IBStudy(study.spec,arrays)
        y, = refined.materials.fiber_fields(study.parameters.initial)
        np.testing.assert_allclose(y,np.repeat(v,8,axis=0),atol=1e-12)
        self.assertGreater(self.solve(study,"sheet")["jacobian"].min(),.5)
        n.parm("material_elevation1").set(90.)
        with self.assertRaisesRegex(m.IBInputError,"elevation"):
            self.current()

    def test_frozen_background_prediction_and_provenance(self):
        m,n = self.m,self.n
        n.parm("run_background").pressButton()
        folder = Path(n.evalParm("run_path"))
        info = self.wait()
        self.assertGreater(info["calls"],2)
        result = load(folder/"results.json")
        self.assertEqual(result["diagnosis"]["rank"],1)
        self.assertAlmostEqual(result["values"]["tissue.E"],100.,places=4)
        self.assertEqual(load(folder/"frozen.json")["before_solve"],result["search_calls"]+1)
        self.assertLess(result["check_rms"],.001)
        self.assertIn("Parameter sensitivity",Path(m.ib_report_button(self.kw)).read_text())
        n.parm("view_case").set(2)
        n.parm("show_results").pressButton()
        self.assertTrue(n.evalParm("view_results"))
        output = self.geometry("output")
        self.assertEqual(len(output.prims()),48)
        self.assertTrue(output.findPrimAttrib("green_strain"))
        self.assertEqual(output.attribValue("inverse_case"),"grip")
        g = m.ib_extract(self.kw).geometry()
        self.assertEqual(len(g.points()),1)
        self.assertAlmostEqual(g.point(0).attribValue("predicted"),8.,places=4)
        self.assertEqual(g.point(0).attribValue("role"),"check")
        self.assertEqual(g.point(0).attribValue("unit"),"N")
        n.parm("deformation").set(3.)
        np.testing.assert_allclose(self.geometry("output").pointFloatAttribValues("P"),output.pointFloatAttribValues("P"))
        reader = m.ib_reader(self.kw)
        self.assertTrue(reader.node("output").geometry().points())
        n.parm("data_value1").set(.06)
        with self.assertRaisesRegex(m.IBInputError,"differ"):
            m.ib_finished(n)
        n.parm("data_value1").set(.05)
        self.assertAlmostEqual(m.ib_apply(self.kw)["material_E1"],100.,places=4)
        n.parm("material_E1").set(60.)
        data = folder/"best/case_002/state.npz"
        with data.open("ab") as file:
            file.write(b"changed")
        with self.assertRaisesRegex(m.IBInputError,"changed"):
            m.ib_current(n,True)

    def test_budget_restart_and_checkpoint_binding(self):
        m,n = self.m,self.n
        n.parm("limit").set(1)
        old = Path(m.ib_launch(self.kw))
        self.wait()
        result = load(old/"results.json")
        self.assertEqual(result["stop"],"solve budget")
        self.assertAlmostEqual(result["values"]["tissue.E"],60.)
        self.assertIn("Restart from Best"," ".join(result["warnings"]))
        path = old/"checkpoint.json"
        saved = path.read_bytes()
        damaged = load(path)
        damaged["values"]["tissue.E"] = 80.
        m.ib_save(path,damaged)
        with self.assertRaisesRegex(m.IBInputError,"checkpoint changed"):
            m.ib_prepare(n,True,True)
        path.write_bytes(saved)
        n.setParms(dict(limit=80,iterations=20,timeout=90.))
        with self.assertRaisesRegex(m.IBInputError,"differ"):
            m.ib_finished(n)
        for key,value in (("data_value1",.055),("load_steps",3),("material_E1",66.)):
            before = n.evalParm(key)
            n.parm(key).set(value)
            with self.assertRaisesRegex(m.IBInputError,"differ"):
                m.ib_prepare(n,True,True)
            n.parm(key).set(before)
        run = Path(m.ib_restart(self.kw))
        self.wait()
        self.assertNotEqual(run,old)
        self.assertEqual(load(run/"manifest.json")["warm"],load(path)["values"])
        self.assertAlmostEqual(load(run/"results.json")["values"]["tissue.E"],100.,places=4)
        self.assertEqual(path.read_bytes(),saved)
        self.assertEqual(load(old/"results.json"),result)

    def test_cancel_warm_restart_and_rank_warning(self):
        m, n = self.m,self.n
        m.ib_example(n,"ambiguity")
        n.setParms(dict(starts=2,limit=50))
        root = Path(m.ib_launch(self.kw))
        deadline = time.monotonic()+30
        while not (root/"checkpoint.json").is_file() and time.monotonic() < deadline:
            time.sleep(.02)
        self.assertTrue((root/"checkpoint.json").is_file())
        n.parm("stop_run").pressButton()
        self.wait("cancelled")
        first = load(root/"checkpoint.json")["values"]
        folder = Path(m.ib_restart(self.kw))
        self.assertNotEqual(folder,root)
        self.assertEqual(load(folder/"manifest.json")["warm"],first)
        self.wait()
        report = load(folder/"results.json")
        self.assertEqual(report["diagnosis"]["rank"],1)
        self.assertEqual(len(report["parameters"]),2)
        self.assertIsNone(report["parameters"][0]["local_sd"])
        self.assertIn("distinguishable"," ".join(report["warnings"]))
        self.assertFalse((root/"results.json").exists())

    def test_noise_refits_profile_and_blind_independence(self):
        m = self.m
        raw = basic([dict(fx=5.,sigma=.05,rho=.6,region="xmax") for i in range(4)],
                    noise_runs=3, seed=11, profile=1, steps=3, loss="quadratic")
        raw["cases"][0].update(kind="displacement",value=.05)
        raw["variables"][0].update(scale="linear",min=50.,max=150.)
        raw["cases"].append(dict(name="blind",kind="displacement",region="xmax",value=.07,role="check"))
        raw["channels"][0]["rows"].append(dict(case="blind",region="xmax",fx=90.,sigma=.01))
        study = m.IBStudy(raw,m.ib_grid(1,3))
        engine = m.IBSearch(study,BINARY,self.work)
        stop = engine.optimize()
        diag = engine.diagnose()
        profile = engine.profile()
        self.assertGreaterEqual(len(profile),3)
        self.assertAlmostEqual(diag["local_sd"][0],np.sqrt((1+3*.6)/4),places=6)
        checkpoint = self.work/"checkpoint.json"
        saved = checkpoint.read_bytes()
        noise = engine.noise_refits()
        self.assertEqual(noise["successful"],3)
        self.assertEqual(checkpoint.read_bytes(),saved)
        rng = np.random.default_rng(np.random.SeedSequence([11,923]))
        with (self.work/"noise_refits.csv").open() as file:
            fitted = [float(row["tissue.E"]) for row in csv.DictReader(file)]
        expected = [100.+study.noise.draw(rng).mean() for _ in range(3)]
        np.testing.assert_allclose(fitted,expected,atol=.00005)
        data = m.ib_final(engine,stop,diag,profile,m.ib_sections(self.n)[1],noise)
        self.assertAlmostEqual(data["values"]["tissue.E"],100.)
        self.assertGreater(data["check_rms"],8000.)
        self.assertEqual(data["correlated_groups"],1)
        with np.load(self.work/"sensitivity.npz") as fields:
            np.testing.assert_allclose(fields["physical"],.05,atol=1.e-7)

    def test_sparse_import_and_unit_prefixes(self):
        m = self.m
        units = m.IBUnits({})
        for kind, symbol, expected in (("stress","MPa",1.), ("stress","mPa",1.e-9),
                                      ("force","MN",1.e6), ("force","mN",.001), ("moment","MN·mm",1.e6),
                                      ("length","μm",.001), ("force","µN",1.e-6), ("ratio","με",1.e-6)):
            self.assertAlmostEqual(units.factor(kind, symbol)/expected, 1.)
        rows = m.ib_table("\ufeffcase\tux\tuy\r\npull\t0\t.04\r\npull\t.05\t\r\n","TSV")
        self.assertEqual(rows, [dict(case="pull",ux="0",uy=".04"),dict(case="pull",ux=".05")])
        for text in ("case,ux\npull,.05\n,.1", "role,ux\ncheck,.1\n,.06",
                     "i,j,frame,du\n0,0,a,0\n,,a,2", "\tux\tuy\n1\t0\t0"):
            with self.subTest(text=text), self.assertRaises(m.IBInputError):
                m.ib_table(text,"incomplete")
        for row in (dict(ux=0.,sigma_uy=.02),dict(kind="displacement",component="x",value=.1,unit_ux="mm"),
                    dict(exx=5.,unit="%",sigma=1.e-323)):
            with self.assertRaises(m.IBInputError):
                m.IBStudy(basic([row]),m.ib_grid(1,3))
        sparse = [dict(ux=.02,sigma_uy=.003),dict(ux=.05,uy=.004,sigma_uy=.003)]
        s = m.IBStudy(basic(sparse),m.ib_grid(1,3))
        np.testing.assert_allclose(s.sd,[1.,1.,.003])

    def test_local_projection_and_axial_measurements(self):
        m = self.m
        rows = [dict(kind=k,frame="camera",component="uu",x=.15,y=.33,z=.65,value=0.)
                for k in ("image_log","image_almansi")]
        rows.append(dict(kind="green",component="aa",point=0,value=0.))
        spec = basic(rows, mode="forward")
        spec["frames"] = [dict(name="camera")]
        s = m.IBStudy(spec,m.ib_grid(1,3))
        F = np.tile(np.diag([1.1,1.,1.]),(len(s.mesh.c),1,1))
        sampled = s.operators["pull"][0][2].ids[0]
        # Another cell can be edge-on to the camera with a valid full 3D determinant.
        F[(sampled+1)%len(F)] = [[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]]
        out = np.empty_like(s.y)
        s.predictions(s.cases[0],dict(F=F),out,False)
        np.testing.assert_allclose(out,[np.log(1.1),.5*(1.-1./1.1**2),0.],atol=1.e-12)
        F[sampled] = F[(sampled+1)%len(F)]
        with self.assertRaisesRegex(m.IBSolveError,"folded"):
            s.predictions(s.cases[0],dict(F=F),out,False)
        rows[-1]["component"] = "rr"
        with self.assertRaisesRegex(m.IBInputError,"radius"):
            m.IBStudy(spec,m.ib_grid(1,3))

    def test_skin_connectivity_cavity_and_reference_precision(self):
        m = self.m
        for pts, cells in [
                ([[0,0,0],[1,0,0],[0,1,0],[.25,.25,0]], [[0,1,2],[1,0,3]]),
                ([[0,0,0],[1,0,0],[0,1,0],[0,0,1],[.25,.25,.25]], [[0,1,2,3],[1,0,2,4]]),
                ([[0,0,0],[1,0,0],[0,1,0],[2,0,0],[2,1,0]], [[0,1,2],[1,3,4]])]:
            with self.assertRaises(m.IBInputError):
                m.IBMesh(dict(points=pts,cells=cells))
        mesh = m.ib_grid(3,3)
        cells, x = mesh["cells"], mesh["points"]
        c = cells[~np.all(abs(x[cells].mean(1)-.5)<1./6,axis=1)]
        solid = m.IBMesh(dict(points=x,cells=c))
        with self.assertRaisesRegex(m.IBInputError,"one closed"):
            m.ib_closed(solid,solid.facets)
        inner = solid.facets[np.all(abs(x[solid.facets]-.5)<.4,axis=(1,2))]
        m.ib_closed(solid,inner)
        self.assertAlmostEqual(m.ib_enclosed(solid,inner,x),1./27)
        grid = m.ib_grid(2,3)
        grid["points"] += 1.e9
        moved = m.IBMesh(grid)
        f = moved.gradients((moved.x-1.e9)*1.e-8)
        np.testing.assert_allclose(f-np.eye(3)*1.00000001,0.,atol=1.e-15)

    def test_refinement_preserves_sensor_and_support_membership(self):
        m = self.m
        for dim in (2,3):
            for edge in (.5,.35):
                boxes = [dict(name="roi",min=[0,0,0],max=[edge,1,1])]
                parent = m.IBMesh(m.ib_grid(2,dim), boxes)
                parent.select("xmin",True)
                parent.select("box:roi",True)
                parent.select("box:roi")
                child = m.IBMesh(m.ib_refine(parent), boxes)
                if edge == .5:
                    m.ib_check_subdivision(parent,child)
                else:
                    with self.assertRaisesRegex(m.IBInputError,"box:roi"):
                        m.ib_check_subdivision(parent,child)

    def test_no_load_and_equivalent_units(self):
        m = self.m
        for i, (size, length, stress, E) in enumerate(((1.,"mm","MPa",100.),(.001,"m","Pa",1.e8))):
            spec = basic([],mode="forward")
            spec.update(materials=[dict(name="tissue",law="neo",nu=0.,E=E)], variables=[],
                        units=dict(length=length,stress=stress,thickness=size))
            spec["cases"][0]["value"] = .0005
            s = m.IBStudy(spec,m.ib_grid(2,2,size))
            state = self.solve(s,f"low_{i}")
            self.assertAlmostEqual(state["u"][:,0].max()/size,np.hypot(1.,5.e-6)+5.e-6-1.,places=10)
        s = m.ib_example(self.n,"tube")
        c = s.cases[0]
        zero = dict(s.parameters.initial, **{c.name+".load":0.})
        state = self.solve(s,"unloaded",zero)
        np.testing.assert_array_equal(state["u"],0.)
        np.testing.assert_array_equal(state["reaction"],0.)
        _, vals = c.boundary(zero)
        with self.assertRaisesRegex(m.IBSolveError,"internal forces"):
            c.reactions(state["u"],np.ones_like(state["u"]),vals,1.e-5,stress_scale=100.)

    def test_prescribed_components_and_sensitivity_budget(self):
        m = self.m
        spec = basic([dict(ux=.05,region="xmax")],mode="sensitivity",limit=1)
        with self.assertRaisesRegex(m.IBInputError,"budget"):
            m.IBStudy(spec,m.ib_grid(2,3))
        spec.update(variables=[dict(target="pull.load",min=.01,max=.1)],
                    cases=[dict(name="pull",kind="displacement",region="xmax",value=.05)])
        spec["settings"]["limit"] = 3
        m.IBStudy(spec,m.ib_grid(2,3))
        for row in (dict(uy=0.,region="xmax"),dict(ux=0.,region="xmin")):
            spec["channels"][0]["rows"] = [row]
            with self.assertRaisesRegex(m.IBInputError,"prescribed"):
                m.IBStudy(spec,m.ib_grid(2,3))

    def test_report_subsampling_and_coordinate_conventions(self):
        m = self.m
        rows = [dict(kind="image_green",frame=f,component="uv",value=0.,shear=h)
                for f in ("one","two") for h in ("engineering","tensor")]
        spec = basic(rows,mode="forward")
        spec["frames"] = [dict(name="one"),dict(name="two",u=[0,1,0],v=[-1,0,0])]
        s = m.IBStudy(spec,m.ib_grid(1,3))
        records, groups = m.ib_summary_rows(s,np.arange(4),s.y)
        self.assertEqual(len(groups),4)
        dense = [dict(item) for item in records*4000]
        dense[-1]["standardized_error"] = -160.
        ids = m.ib_preview_indices(dense)
        self.assertIn(len(dense)-1,ids)
        self.assertEqual(len(set(ids)),12000)
        np.testing.assert_array_equal(np.bincount(np.asarray(ids)%4),3000)

    def test_launch_replay_and_mixed_run_guards(self):
        m, n = self.m,self.n
        n.setParms(dict(mode="forward"))
        folder = Path(m.ib_launch(self.kw))
        self.wait()
        status = folder/"status.json"
        old = status.read_bytes()
        self.assertNotEqual(m.ib_worker(folder,BINARY),0)
        self.assertEqual(status.read_bytes(),old)
        m.ib_current(n,True)
        def damage(path):
            data = path.read_bytes()
            path.write_bytes(data+b" ")
            return data
        path = folder/"input/study.json"
        data = damage(path)
        with self.assertRaisesRegex(m.IBInputError,"Changed run input"):
            m.ib_current(n,True)
        path.write_bytes(data)
        path = folder/"measurements.csv"
        data = damage(path)
        self.assertIsNone(m.ib_report_button(self.kw))
        self.assertIn("changed",n.evalParm("setup_report"))
        path.write_bytes(data)
        # A distinct snapshot of exactly the same study must not accept a swapped result and status.
        second = Path(m.ib_write(self.kw))
        for key in ("status.json","results.json"):
            (second/key).write_bytes((folder/key).read_bytes())
        with self.assertRaisesRegex(m.IBInputError,"different run"):
            m.ib_finished(n)

    def test_load_increments_and_missing_states(self):
        m, n = self.m, self.n
        n.parm("load_steps").set(4)
        run = Path(m.ib_launch(self.kw))
        self.wait()
        summary = load(run/"results.json")
        self.assertEqual(summary["settings"]["load_steps"],4)
        self.assertAlmostEqual(summary["values"]["tissue.E"],100.,places=4)
        self.assertLess(summary["check_rms"],.001)
        with (run/"increments.csv").open() as stream:
            history = list(csv.DictReader(stream))
        self.assertEqual(len(history),10)
        self.assertEqual([float(r["fraction"]) for r in history[:5]],[0.,.25,.5,.75,1.])
        self.assertTrue(all(float(r["min_J"])>0 and float(r["force_balance"])<1.e-5 for r in history))
        self.assertIn("increments.csv",(run/"report.html").read_text())
        n.parm("view_case").set(2)
        self.assertTrue(m.ib_open(self.kw))
        self.assertEqual(len(self.geometry("output").prims()),48)
        # The independently readable final field and the original path are both kept.
        sub = run/"best/case_002/output"
        self.assertEqual((sub/"step_4.vtu").read_bytes(), (sub/"solution.vtu").read_bytes())
        self.assertTrue((sub/"load_path.pvd").is_file())
        n.parm("load_steps").set(1)
        with self.assertRaisesRegex(m.IBInputError,"differ"):
            m.ib_finished(n)
        study = m.ib_example(n,"tube")
        self.assertNotIn("load_steps", study.spec["settings"])
        n.parm("load_steps").set(3)
        s = self.current()
        a = self.solve(study,"direct")
        b = self.solve(s,"ramped")
        np.testing.assert_allclose(a["u"],b["u"],rtol=1.e-7,atol=1.e-8)
        folder = self.work/"ramped"
        output = folder/"output"
        (output/"step_1.vtu").write_bytes((output/"step_3.vtu").read_bytes())
        p, c = s.parameters.initial,s.cases[0]
        with self.assertRaisesRegex(m.IBSolveError,"increment 1/3"):
            m.ib_read_ramp(s,c,p,folder,c.boundary(p)[1])

    def test_measured_forces_on_shared_edge(self):
        m = self.m
        spec = basic([],mode="forward")
        spec["cases"] = [dict(name="pull",kind="nodal",region="xmax",samples=[dict(point=26,fx=.2)],
                              extra=[dict(kind="nodal",region="ymax",samples=[dict(point=26,fy=.3)])])]
        for count in (1,3):
            spec["settings"]["load_steps"] = count
            s = m.IBStudy(spec,m.ib_grid(2,3))
            st = self.solve(s,f"shared_{count}")
            np.testing.assert_allclose(st["reaction"].sum(0),[-.2,-.3,0.],atol=1.e-9)

    def test_failed_search_and_corrupt_snapshot(self):
        m,n = self.m,self.n
        n.setParms(dict(timeout=.00001))
        p = Path(m.ib_launch(self.kw))
        self.wait("failed")
        self.assertFalse((p/"results.json").exists())
        self.assertTrue(list(p.rglob("solver.log")))
        with (p/"input/study.json").open("a") as f:
            f.write(" ")
        with self.assertRaisesRegex(m.IBInputError,"Changed run input"):
            m.ib_restore(p)


if __name__ == "__main__":
    unittest.main(verbosity=2)
