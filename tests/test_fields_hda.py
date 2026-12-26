"""Exercise the packaged Fields & Flow OBJ, real solver and Read PVD under hython."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import hou
import numpy as np

BASE = Path(__file__).resolve().parents[1]
BINARY = Path(os.environ.get("POLYFEM_BIN", BASE.parent / "polyfem/build/PolyFEM_bin")).resolve()
TYPE = "stevenabramowitch::dev::PolyFEMFields::1.0"
ASSET = BASE / "object_stevenabramowitch.dev.PolyFEMFields.1.0.hdanc"
READER = BASE / "object_readPVD.1.0.hdanc"
sys.path.insert(0, str(BASE / "src"))
from common import msh_parser, section_build, vtu_parser
from fields import runtime_manifest


def values(geo, field):
    return np.asarray(geo.pointFloatAttribValues(field)).reshape(len(geo.points()), -1)


def close(actual, expected, tolerance=1.e-9):
    np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=0.0)


def grid(path, dim, n=2):
    """Regular quad/hex mesh with sparse, reverse-ordered labels and tagged end facets."""
    import itertools
    points = list(itertools.product(range(n+1), repeat=dim))
    ids = {p: (len(points)-i)*11 for i, p in enumerate(points)}
    cells = []
    for x, y, *z in itertools.product(range(n), repeat=dim):
        corners = [(x+i, y+j) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))]
        if dim == 3:
            corners = [(*q, z[0]+k) for k in (0, 1) for q in corners]
        cells.append((3 if dim == 2 else 5, 17, corners))
    for x, tag in ((0, 31), (n, 47)):
        for y, *z in itertools.product(range(n), repeat=dim-1):
            corners = [(x, y), (x, y+1)] if dim == 2 else [
                (x, y, z[0]), (x, y+1, z[0]), (x, y+1, z[0]+1), (x, y, z[0]+1)]
            cells.append((1 if dim == 2 else 3, tag, corners))
    with path.open("w") as stream:
        print("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n2", file=stream)
        print(f'{dim-1} 31 "Cold face"\n{dim-1} 47 "Hot face"', file=stream)
        print("$EndPhysicalNames\n$Nodes", len(points), sep="\n", file=stream)
        for p in points:
            print(ids[p], *[v/n for v in (*p, 0)[:3]], file=stream)
        print("$EndNodes\n$Elements", len(cells), sep="\n", file=stream)
        for i, (kind, tag, corners) in enumerate(cells, 1):
            print(i, kind, 2, tag, tag, *[ids[v] for v in corners], file=stream)
        print("$EndElements", file=stream)


class Fields(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert not hou.isUIAvailable(), "Use a disposable hython process"
        assert BINARY.is_file(), BINARY
        print("PolyFEM binary", BINARY, hashlib.sha256(BINARY.read_bytes()).hexdigest())

    def setUp(self):
        # Clearing a scene can restore an older copy in the user otls directory.
        for asset in (ASSET, READER):
            hou.hda.installFile(str(asset), oplibraries_file=None, force_use_assets=True)
            assert hou.hda.definitionsInFile(str(asset))[0].isCurrent()
        temp = tempfile.TemporaryDirectory(prefix="PolyFEM fields ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.addCleanup(lambda: hou.hipFile.clear(suppress_save_prompt=True))
        hou.hipFile.setName(str(self.root / "fields test.hipnc"))
        self.node = hou.node("/obj").createNode(TYPE, "field_case")
        self.assertEqual(Path(self.node.type().definition().libraryFilePath()), ASSET)
        self.node.parm("polyfem_bin").set(str(BINARY))
        self.mod = self.node.hdaModule()
        self.kw = {"node": self.node}

    def solve(self, **parms):
        node = self.node
        node.setParms(parms)
        node.parm("run_background").pressButton()
        run = self.mod._run_for(node)
        self.assertTrue(run, node.evalParm("setup_report"))
        try:
            code = run["popen"].wait(timeout=90)
        except subprocess.TimeoutExpired:
            self.mod.stop_run(self.kw)
            raise
        self.mod.poll_runs()
        self.output = Path(node.evalParm("working_dir")) / "output"
        self.assertEqual(code, 0, (self.output / "log.txt").read_text()[-1500:])
        status = json.loads((self.output / "run-manifest.json").read_text())
        self.assertEqual(status["completion"]["status"], "completed")
        node.parm("show_results").pressButton()
        self.assertTrue(node.evalParm("view_results"), node.evalParm("result_report"))
        self.result = node.displayNode().geometry()
        self.assertIsNotNone(self.result, node.node("FIELD_RESULTS").errors())
        self.assertTrue(len(self.result.prims()))
        pvd = str(self.output / "fields.pvd")
        self.steps = vtu_parser.read_pvd(pvd)
        last = vtu_parser.load_block(pvd, len(self.steps)-1, "Volume", False)
        self.assertIsNotNone(last)
        self.points = last["points"]
        self.fields = last["point_data"]
        self.assertTrue(all(np.isfinite(a).all() for a in self.fields.values()))
        self.assertEqual(self.result.attribValue("step"), len(self.steps)-1)
        self.assertEqual(self.result.attribValue("simulation"), node.evalParm("simulation"))
        print("Solved", node.evalParm("simulation"), len(self.steps), "frames",
              sorted(self.fields), status["build"]["sources"]["polyfem"]["commit"][:12])

    def reader(self, field):
        node = self.mod.open_read_pvd(self.kw)
        self.assertIsNotNone(node)
        self.assertFalse(node.evalParm("show_deformed"))
        self.assertEqual(node.evalParm("color_attrib"), field)
        self.assertEqual(Path(node.evalParm("PVD_file")), self.output / "fields.pvd")
        self.assertGreater(len(node.node("output").geometry().prims()), 0)
        return node

    def test_asset_and_examples(self):
        node = self.node
        self.assertTrue(node.matchesCurrentDefinition())
        self.assertEqual(Path(node.type().definition().libraryFilePath()), ASSET)
        for _, relpath, section in section_build.manifest_entries(runtime_manifest.PARTS):
            self.assertEqual(node.type().definition().sections()[section].contents(),
                             (BASE / "src").joinpath(*relpath).read_text())
        for mode in ("laplace", "electric", "helmholtz", "diffusion",
                     "biharmonic", "navier", "stokes", "thermo"):
            node.parm("simulation").set(mode)
            node.updateParmStates()
            flow = mode in ("stokes", "navier")
            self.assertEqual(node.parm("viscosity").isHidden(), not flow)
            self.assertEqual(node.parm("tend").isHidden(), mode != "diffusion")
            self.assertEqual(node.parm("wavenumber").isHidden(), mode != "helmholtz")
            node.parm("check_setup").pressButton()
            plan = self.mod.build_problem(node)
            self.assertIn("facets", node.evalParm("setup_report"))
            preview = node.displayNode().geometry()
            self.assertFalse(node.node("BOUNDARIES").errors())
            self.assertEqual(preview.attribValue("domain_dimension"), 2 if flow else 3)
            np.testing.assert_array_equal(preview.primIntAttribValues("sideset")[:len(plan["ids"])], plan["ids"])
            node.parm("edit_boundaries").pressButton()
            other = self.mod.build_problem(node)
            self.assertEqual(plan["data"], other["data"])
            np.testing.assert_array_equal(plan["ids"], other["ids"])
            node.parm("boundary_setup").set("example")
        self.assertFalse((self.root / "polyfem").exists())

    def test_poisson_flux_and_electric(self):
        self.solve(simulation="laplace", mesh_source="square", order=2, rhs="1", right="0")
        x = self.points[:, 0]
        close(self.fields["solution"], x*(x-1)/2)
        close(self.fields["solution_gradient"][:, 0], x-.5)
        self.assertEqual(len(self.result.prims()), 4*32)
        reader = self.reader("solution")
        reader.setParms({"show_deformed": 1, "derived": 1})
        result = reader.node("OUT_result").geometry()
        self.assertFalse(result.findPointAttrib("solution_mag"))
        close(values(result, "P"), self.points, 1e-6)
        close(values(result, "solution")[:, 0], x*(x-1)/2, 1e-6)
        self.assertEqual(len(result.prims()), 4*32)
        rm = reader.hdaModule()
        labels = rm.color_field_menu({"node": reader})
        self.assertIn("Scalar Solution", labels[labels.index("solution")+1])
        self.assertNotIn("solution_mag", labels)
        self.assertIn("Scalar Solution", rm.legend_title_text(reader))
        self.assertIsNone(rm.quantity_dimension("solution", 1))
        self.assertEqual(rm.quantity_dimension("solution", 3), "length")
        self.assertEqual(rm._quantity_header(dict(field="solution", value="auto", label=""), 1),
                         "scalar solution")
        self.node.parm("edit_boundaries").pressButton()
        self.solve(simulation="electric", rhs="0", epsilon=2., scalar_bc2="flux", value2="1")
        close(self.fields["solution"], self.points[:, 0]/2)
        close(values(self.result, "electric_field")[:, 0], -.5, 1e-6)

    def test_signed_scalar_spreadsheet(self):
        from test_export_data import export, set_quantity, set_region, table

        self.solve(simulation="laplace", left="-2", right="1", divisions=2)
        reader = self.reader("solution")
        # The unit override would multiply displacement by 1000. This scalar
        # has unknown units. Check the actual workbook and its signed values.
        reader.setParms(dict(export_regions=1, export_quantities=1, export_forces=0,
                             export_units=2, export_unit_length=3))
        set_region(reader, 1, "all", "Cube")
        set_quantity(reader, 1, "solution", "auto", stats=("min", "max", "mean"))
        summary, sheets = export(reader)
        self.assertTrue(Path(summary["path"]).is_relative_to(self.root))
        columns = table(sheets["Data"])
        for statistic, expected in (("min", -2), ("max", 1), ("mean", -.5)):
            close(columns["Cube: scalar solution, " + statistic], [expected])

    def test_diffusion_exact_history(self):
        # u=x²+2Dt solves u_t=D Δu. This also distinguishes the diffusion
        # coefficient from its reciprocal and checks the initial state.
        self.solve(simulation="diffusion", order=2, diffusivity=.2, time_steps=3,
                   tend=.3, left=".4*t", right="1+.4*t", initial="x^2")
        close([t for t, _ in self.steps], [0, .1, .2, .3])
        self.node.parm("frame_mode").set("playbar")
        for i, (t, _) in enumerate(self.steps):
            data = vtu_parser.load_block(str(self.output / "fields.pvd"), i, "Volume")
            close(data["point_data"]["solution"], data["points"][:, 0]**2 + .4*t, 2.e-8)
            hou.setFrame(i+1)
            geo = self.node.displayNode().geometry()
            self.assertEqual(geo.attribValue("step"), i)
            close(values(geo, "field_value")[:, 0], values(geo, "P")[:, 0]**2 + .4*t, 1.e-6)
        self.node.setParms({"frame_mode": "step", "result_step": 1})
        self.assertEqual(self.node.displayNode().geometry().attribValue("step"), 1)

    def test_nonzero_diffusion_source(self):
        # The mass density 1/D multiplies the source as well as the time
        # derivative. Uniform u=.4*t requires f=-.4 at any diffusivity.
        self.solve(simulation="diffusion", mesh_source="square", diffusivity=.2, time_steps=3,
                   tend=.3, left=".4*t", right=".4*t", rhs="-.4")
        for i, (t, _) in enumerate(self.steps):
            data = vtu_parser.load_block(str(self.output / "fields.pvd"), i, "Volume")
            close(data["point_data"]["solution"], .4*t, 1.e-8)

    def test_helmholtz_and_biharmonic(self):
        # Constant solution with nonzero wave term, followed by a linearity
        # check of BOTH unknowns in the two-field biharmonic formulation.
        self.solve(simulation="helmholtz", left="2", right="2", wavenumber=1.5, rhs="4.5")
        close(self.fields["solution"], 2.)
        self.solve(simulation="biharmonic", biharmonic_rhs="1")
        a, b = self.fields["solution"], self.fields["auxiliary"]
        self.assertGreater(np.max(np.abs(a)), 1.e-6)
        self.assertGreater(np.max(np.abs(b)), 1.e-5)
        edge = ((self.points == 0) | (self.points == 1)).any(axis=1)
        close(a[edge], 0)
        self.assertGreater(max(self.result.pointFloatAttribValues("field_value")), 1.e-6)
        self.solve(biharmonic_rhs="-2")
        close(self.fields["solution"], -2*a)
        close(self.fields["auxiliary"], -2*b)

    def test_biharmonic_one_interior_node(self):
        # For this Freudenthal cube the one free value follows by eliminating
        # the auxiliary from K v = -F (interior) and K u + M v = 0 (all).
        # Consistent tetrahedral M_ij = volume*(1+delta_ij)/20. A centroid
        # rule instead returns exactly zero despite successful completion.
        self.solve(simulation="biharmonic", mesh_source="cube", divisions=2, biharmonic_rhs="1")
        center = (self.points == .5).all(axis=1)
        self.assertTrue(center.any())
        close(self.fields["solution"][center], 7/21888)
        close(self.fields["auxiliary"][center], -55/1824)
        close(self.fields["solution"][~center], 0.)

    def _triangle_integrals(self, order):
        # Reconstruct the Galerkin residual independently. A collapsed 4x4
        # Gauss grid integrates polynomials through degree six on a triangle.
        msh = msh_parser.read_msh(str(self.output.parent / "input/domain.msh"))
        g, w = np.polynomial.legendre.leggauss(4)
        r, s = (a.ravel() for a in np.meshgrid((g+1)/2, (g+1)/2))
        L = np.column_stack(((1-r)*(1-s), r, (1-r)*s))
        for ids in msh["cells"]["tri"]["corners"]:
            xy = msh["points"][ids, :2]
            J = xy[1:]-xy[0]
            weights = np.outer(w, w).ravel()*(1-r)*abs(np.linalg.det(J))/4
            gradients = np.linalg.inv(np.column_stack((np.ones(3), xy)))[1:].T
            if order == 1:
                N, D = L, np.broadcast_to(gradients, (len(L), 3, 2))
            else:
                i, j = np.array([0, 1, 2]), np.array([1, 2, 0])
                xy = np.vstack((xy, (xy[i]+xy[j])/2))
                N = np.hstack((L*(2*L-1), 4*L[:, i]*L[:, j]))
                D = np.concatenate(((4*L[:, :, None]-1)*gradients,
                                    4*(L[:, i, None]*gradients[j]+L[:, j, None]*gradients[i])), axis=1)
            vertices = np.argmin(np.linalg.norm(self.xy[:, None, :]-xy, axis=2), axis=0)
            close(self.xy[vertices], xy)
            yield vertices, N, D, weights

    def test_wave_and_advection_residuals(self):
        # Constant solutions and a parabolic channel do not detect missing
        # wave or convective quadrature. Integrate against every free test.
        for order in (1, 2):
            self.solve(simulation="helmholtz", mesh_source="square", divisions=3,
                       left="0", right="1", rhs="0", wavenumber=1.5, order=order)
            self.xy, index = np.unique(self.points[:, :2].round(10), axis=0, return_index=True)
            u = self.fields["solution"][index]
            residual = np.zeros(len(u))
            for ids, N, D, w in self._triangle_integrals(order):
                grad = np.einsum("qid,i->qd", D, u[ids])
                residual[ids] += (np.einsum("q,qid,qd->i", w, D, grad)
                                  - 1.5**2 * N.T @ (w*(N@u[ids])))
            free = (self.xy[:, 0] > 0) & (self.xy[:, 0] < 1)
            close(residual[free], 0.)
            close(u[self.xy[:, 0] == 1], 1.)

        self.solve(simulation="navier", mesh_source="square", divisions=3, viscosity=1.,
                   boundary_setup="custom", sidesets=1, region1="all", flow_bc1="velocity",
                   velocity11="y^2", velocity12="x^2")
        self.xy, index = np.unique(self.points[:, :2].round(10), axis=0, return_index=True)
        v = self.fields["velocity"][index, :2]
        p = self.fields["pressure"][index]
        residual = np.zeros_like(v)
        for ids, N, D, w in self._triangle_integrals(2):
            grad = np.einsum("qid,ic->qcd", D, v[ids])
            residual[ids] += np.einsum("q,qid,qcd->ic", w, D, grad)
            residual[ids] += np.einsum("q,qi,qd,qcd->ic", w, N, N@v[ids], grad)
            residual[ids] -= np.einsum("q,qic,q->ic", w, D, N@p[ids])
        free = ((self.xy > 0) & (self.xy < 1)).all(axis=1)
        close(v[~free], self.xy[~free, ::-1]**2)
        close(residual[free], 0., 1.e-8)

    def test_mixed_biharmonic_refinement(self):
        # p(s) and its first derivative vanish at either end. The solution
        # u=256*p(x)*p(y) has zero value and normal derivative at every edge.
        # Supply Δ²u and measure both u and Δu on distinct mesh nodes.
        def p(s):
            return s**2 * (1-s)**2

        def d2(s):
            return 2-12*s+12*s**2

        rhs = "256*(24*(x^2*(1-x)^2+y^2*(1-y)^2)+2*(2-12*x+12*x^2)*(2-12*y+12*y^2))"
        previous = np.array([np.inf, np.inf])
        for n in (4, 8, 16, 32):
            self.solve(simulation="biharmonic", mesh_source="square", divisions=n, biharmonic_rhs=rhs)
            points, first = np.unique(self.points, axis=0, return_index=True)
            self.assertEqual(len(points), (n+1)**2)
            x, y = points[:, :2].T
            truth = 256*p(x)*p(y), 256*(d2(x)*p(y)+p(x)*d2(y))
            errors = np.array([np.linalg.norm(self.fields[k][first]-target) / np.linalg.norm(target)
                               for k, target in zip(("solution", "auxiliary"), truth)])
            print("Biharmonic relative nodal errors", n, errors)
            self.assertTrue((errors < previous).all())
            previous = errors
        self.assertLess(previous.max(), .10)
        center = self.fields["solution"][first][(x == .5) & (y == .5)]
        close(center, 1., .10)

    def test_planar_channel(self):
        # Unit channel, prescribed u=(4y(1-y),0), zero-traction outlet:
        # pressure drop = 8 mu. Convection vanishes identically.
        for sim in ("stokes", "navier"):
            self.solve(simulation=sim, viscosity=.75)
            x, y = self.points[:, :2].T
            close(self.fields["velocity"][:, 0], 4*y*(1-y))
            close(self.fields["velocity"][:, 1:], 0.)
            close(self.fields["pressure"], 6*(1-x))
            close(values(self.result, "v"), values(self.result, "velocity"))
            reader = self.reader("velocity")
            result = reader.node("OUT_result").geometry()
            self.assertIsNone(result.findPointAttrib("solution"))
            self.assertEqual(len(result.prims()), 128)
            close(values(result, "P"), self.points, 1e-6)
            close(values(result, "velocity"), self.fields["velocity"], 1e-6)
            close(values(result, "pressure")[:, 0], 6*(1-x), 1e-6)
            self.node.setParms({"result_field": "pressure", "section": "none"})
            close(values(self.node.displayNode().geometry(), "field_value")[:, 0], 6*(1-x), 1.e-5)
            self.node.parm("result_field").set("auto")

    def test_convection_and_traction(self):
        # (u · ∇)u=(1,0) for u=(y,1). Pressure distinguishes Stokes
        # from Navier–Stokes even though both velocities agree exactly.
        for mode in ("stokes", "navier"):
            self.solve(simulation=mode, boundary_setup="custom", sidesets=1,
                       region1="all", flow_bc1="velocity", velocity11="y", velocity12="1")
            close(self.fields["velocity"][:, 0], self.points[:, 1])
            close(self.fields["velocity"][:, 1], 1)
            p = self.fields["pressure"]
            expected = -self.points[:, 0] if mode == "navier" else np.zeros(len(p))
            close(p-p[0], expected-expected[0])
        self.node.setParms(dict(simulation="stokes", boundary_setup="example"))
        self.node.parm("edit_boundaries").pressButton()
        self.solve(flow_bc2="traction", velocity21="2")
        close(self.fields["pressure"], 8*(1-self.points[:, 0])-2)

    def test_full_domain_csv(self):
        self.solve(simulation="stokes")
        self.node.setParms(dict(component="x", show_vectors=1))
        self.node.parm("export_csv").pressButton()
        folder = self.output.parent / "exports"
        path = folder / "step_000000.csv"
        first = path.read_bytes()
        data = np.genfromtxt(path, delimiter=",", names=True)
        self.assertEqual(len(data), len(self.points))
        close(data["display_velocity_x"], self.fields["velocity"][:, 0])
        close(data["y"], self.points[:, 1])
        close(data["pressure"], 8*(1-data["x"]))
        self.node.parm("result_field").set("pressure")
        second = self.mod.export_samples(self.kw)
        self.assertEqual(path.read_bytes(), first)
        self.assertNotEqual(path, Path(second))
        self.assertEqual(len(list(folder.glob("*.csv"))), 2)
        self.node.setParms(dict(show_vectors=0, component="auto"))
        self.solve(simulation="diffusion", divisions=3, time_steps=2, tend=.2)
        self.node.setParms(dict(section="z", cut_position=.5, frame_mode="step", result_step=1))
        path = Path(self.mod.export_samples(self.kw))
        data = np.genfromtxt(path, delimiter=",", names=True)
        self.assertEqual(len(data), len(self.points))
        self.assertGreater(len(data), len(self.node.displayNode().geometry().points()))
        close(data["step"], 1)
        close(data["time"], .1)
        close(data["z"].max(), 1.)
        block = vtu_parser.load_block(str(self.output/"fields.pvd"), 1, "Volume")
        close(data["solution"], block["point_data"]["solution"])

    def test_direction_guides_are_display_only(self):
        for sim, expected, sign in (("stokes", "velocity", 1), ("electric", "electric_field", -1)):
            self.solve(simulation=sim, divisions=3)
            self.node.parm("show_vectors").set(1)
            guided = self.node.displayNode().geometry()
            clean = self.node.node("output").geometry()
            self.assertEqual(self.node.renderNode().name(), "output")
            # An Output SOP hides the separate display branch at object level.
            self.assertEqual(self.node.renderNode().type().name(), "null")
            self.assertIsNotNone(guided, self.node.node("VECTOR_GUIDES").errors())
            self.assertEqual(guided.attribValue("arrow_field"), expected)
            self.assertIsNone(clean.findPrimGroup("vector_guides"))
            count = guided.attribValue("arrow_count")
            self.assertGreater(count, 0)
            guides = guided.findPrimGroup("vector_guides").prims()
            self.assertEqual(len(guides), count*(3 if sim == "stokes" else 5))
            points = values(guided, "P")
            first = len(clean.points())
            dx = points[first+count:first+2*count]-points[first:first+count]
            self.assertTrue((sign*dx[:, 0] > 0).all())
            close(dx[:, 1:], 0, 1e-6)
            self.node.parm("show_vectors").set(0)
            self.assertEqual(len(self.node.displayNode().geometry().points()), first)

    def test_unsteady_shear(self):
        for sim in ("stokes", "navier"):
            self.node.parmTuple("initial_velocity").set(("y", "0", "0"))
            self.solve(simulation=sim, mesh_source="cube", divisions=2, transient=1,
                       integrator="BDF2", flow_example="shear", time_steps=3, tend=.3)
            self.assertEqual(len(self.steps), 4)
            for i in range(4):
                frame = vtu_parser.load_block(str(self.output / "fields.pvd"), i, "Volume")
                close(frame["point_data"]["velocity"][:, 0], frame["points"][:, 1], 1.e-7)
                close(frame["point_data"]["velocity"][:, 1:], 0, 1.e-7)

    def test_thermoelastic(self):
        self.solve(simulation="thermo", divisions=3)
        close(self.fields["temperature"], 300+10*self.points[:, 0], 2.e-4)
        fixed = self.points[:, 0] == 0
        close(self.fields["displacement"][fixed], 0, 1.e-7)
        self.assertGreater(self.fields["displacement"][~fixed, 0].max(), 1.e-5)
        reader = self.reader("temperature")
        reader.setParms({"show_deformed": 1, "derived": 1})
        g = reader.node("OUT_result").geometry()
        close(values(g, "P"), self.points+self.fields["displacement"], 1.e-6)
        self.solve(transient=1, time_steps=3, tend=.3)
        self.assertEqual(len(self.steps), 4)
        initial = vtu_parser.load_block(str(self.output / "fields.pvd"), 0, "Volume")
        close(initial["point_data"]["temperature"], 300., 1.e-5)
        close(self.fields["temperature"][fixed], 300., 1.e-5)
        close(self.fields["temperature"][self.points[:, 0] == 1], 310., 1.e-5)


    def test_thermal_flux(self):
        self.node.setParms(dict(simulation="thermo", mesh_source="square"))
        self.node.parm("edit_boundaries").pressButton()
        self.solve(temp_bc2="flux", temperature2="4", conductivity=2., expansion=0.)
        close(self.fields["temperature"], 300 + 2*self.points[:, 0])
        close(self.fields["displacement"], 0.)

    def test_sparse_physical_tags_quads_and_hexes(self):
        for dim in (2, 3):
            path = self.root / f"tagged {dim}.msh"
            grid(path, dim)
            original = path.read_bytes()
            self.node.setParms(dict(mesh_source="msh", msh_file=str(path), boundary_setup="custom",
                                    sidesets=2, order=2))
            self.node.setParms(dict(region1="tag", tag1=999, region2="tag", tag2=47, value2="1"))
            self.assertFalse(self.mod.check_setup_button(self.kw))
            self.assertIn("Cold face", self.node.evalParm("setup_report"))
            self.node.parm("tag1").set(31)
            self.assertTrue(self.mod.check_setup_button(self.kw))
            self.assertIn("Cold face", self.node.evalParm("setup_report"))
            self.solve()
            self.assertEqual(path.read_bytes(), original)
            close(self.fields["solution"], self.points[:, 0])
            close(values(self.result, "field_value"), values(self.result, "P")[:, :1], 1.e-6)
            src = self.output.parent / "input"
            facets = np.loadtxt(src / "sidesets.txt", dtype=int, ndmin=2)
            xyz = msh_parser.read_msh(src / "domain.msh")["points"]
            for row in facets:
                close(xyz[row[1:], 0], row[0]-1)
            self.assertEqual(len(facets), 2**dim)
            self.assertEqual(len(self.result.prims()), 16 if dim == 2 else 96)

    def test_hex_interior_and_uncertainty(self):
        # A field mesh must have the same admissibility as a solid mesh.
        u, v, w = np.array(((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                            (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)), float).T

        def orient(x, y):
            return self.mod._orient(np.column_stack((x, y, w)), "hex",
                                    np.arange(8, dtype=np.int64)[None, :])

        # Positive at every corner and the center, negative between .2 and .3.
        with self.assertRaisesRegex(hou.NodeError, "folded"):
            orient((w-.2)*u, (w-.3)*v)
        for shift, twist, uncertain in ((.25, .1, 0), (1/3, 1e-6, 1)):
            self.assertEqual(orient((w-shift)*u - twist*v, twist*u + (w-shift)*v),
                             (0, uncertain))

    def test_binary_gmsh_41(self):
        from test_export_mesh import to_v41_binary

        plan = self.mod.build_problem(self.node)
        self.mod.write_domain(plan["mesh"], self.root, plan["ids"])
        path = self.root / "binary cube.msh"
        to_v41_binary(str(self.root / "domain.msh"), str(path))
        original = path.read_bytes()
        self.solve(mesh_source="msh", msh_file=str(path))
        close(self.fields["solution"], self.points[:, 0])
        self.assertEqual(path.read_bytes(), original)

    def test_disconnected_components(self):
        source = hou.node("/obj").createNode("geo").createNode("python")
        source.parm("python").set("""
geo = hou.pwd().geometry()
geo.createPoints([(x+i,y,0) for x in (0,2) for i,y in ((0,0),(1,0),(1,1),(0,1))])
geo.createPolygons(((0,1,2),(0,2,3),(4,5,6),(4,6,7)))
""")
        self.node.setParms(dict(mesh_source="sop", source_sop=source.path(),
                                boundary_setup="custom", sidesets=1))
        self.assertFalse(self.mod.check_setup_button(self.kw))
        self.assertIn("disconnected component", self.node.evalParm("setup_report"))
        self.assertFalse(Path(self.node.evalParm("working_dir")).exists())
        self.solve(sidesets=2, region2="xmax", value2="1")
        close(self.fields["solution"], (self.points[:, 0] > 1).astype(float))

        rng = np.random.default_rng(31)
        for width in (3, 4, 8):
            # Compare to a graph flood fill with isolated points as well.
            n = 180
            cells = rng.integers(0, n, size=(45, width))
            graph = [set() for _ in range(n)]
            for cell in cells:
                for vertex in cell:
                    graph[vertex].update(cell)
            expected = np.full(n, -1)
            for vertex in range(n):
                todo = [vertex]
                while todo:
                    other = todo.pop()
                    if expected[other] < 0:
                        expected[other] = vertex
                        todo.extend(graph[other])
            np.testing.assert_array_equal(self.mod._components(cells, n), expected)

    def test_source_sops_groups_and_selection(self):
        geo = hou.node("/obj").createNode("geo")
        source = geo.createNode("python")
        source.parm("python").set("""
geo = hou.pwd().geometry()
p = geo.createPoints(((0,0,0),(1,0,0),(1,1,0),(0,1,0),(.5,.5,0)))
geo.createPolygons(((0,1,4),(1,2,4),(2,3,4),(3,0,4)))
geo.createPointGroup("feed").add((p[0],p[3]))
""")
        node = self.node
        node.setParms(dict(mesh_source="sop", source_sop=node.relativePathTo(source),
                           boundary_setup="custom", sidesets=2))
        node.setParms(dict(region1="group", group1="feed", region2="box", value2="1"))
        node.parmTuple("box_min2").set((.99,0,0))
        self.assertTrue(self.mod.check_setup_button(self.kw), node.evalParm("setup_report"))
        geo2d = node.displayNode().geometry()
        self.assertEqual(geo2d.primIntAttribValues("boundary_face"), (0,1,2,3,-1,-1,-1,-1))
        self.assertEqual(geo2d.primIntAttribValues("sideset")[:4], (0,2,0,1))
        node.setParms(dict(region2="faces", faces2="1"))
        self.solve()
        close(self.fields["solution"], self.points[:, 0])
        # A volume mesh is never treated as a 2D polygon soup.
        box = geo.createNode("box")
        tet = geo.createNode("tetconform")
        tet.setInput(0, box)
        node.setParms(dict(boundary_setup="example", source_sop=tet.path()))
        before = len(tet.geometry().points())
        self.solve()
        self.assertEqual(len(tet.geometry().points()), before)
        self.assertGreater(before, 3)
        close(self.fields["solution"], self.points[:, 0]+.5, 2.e-5)
        node.parm("source_sop").set(box.path())
        self.assertFalse(self.mod.check_setup_button(self.kw))
        self.assertIn("Z = 0", node.evalParm("setup_report"))

    def test_rejections_are_non_destructive(self):
        node = self.node
        folder = Path(node.evalParm("working_dir"))
        def reject(reason, **settings):
            node.setParms(settings)
            self.assertFalse(self.mod.check_setup_button(self.kw), settings)
            self.assertIn(reason, node.evalParm("setup_report"))
            self.assertNotIn("Error generated by Python node", node.evalParm("setup_report"))
            self.assertIsNone(self.mod.write_params_only(self.kw))
            self.assertFalse(folder.exists())
        for expr in ("unknown(x)", "nan", "1e999", "1 ** 2", "[0]", "x+", "sin(x,y)", "t"):
            reject("RHS", rhs=expr)
        reject("positive", rhs="0", simulation="electric", epsilon=0.)
        reject("Poisson", simulation="thermo", poisson=.5)
        reject("positive", simulation="diffusion", diffusivity=-1.)
        node.parm("time_steps").set(0)
        self.assertEqual(node.evalParm("time_steps"), 1)  # hard UI minimum
        reject("Time Steps", diffusivity=1., tend=5.e-7)
        reject("existing Gmsh", simulation="laplace", mesh_source="msh")
        reject("existing Source SOP", mesh_source="sop")
        reject("sideset", mesh_source="square", boundary_setup="custom")
        node.parm("sidesets").set(2)
        reject("Overlaps", region1="all", region2="xmax")
        reject("Remaining Boundary last", region1="rest")
        reject("shared vertex", region1="ymin", value2="1")
        reject("outside", region1="faces", faces1="0-20000000")
        reject("No exterior", faces1="")
        reject("XY mesh", simulation="stokes", region1="xmin", flow_bc1="velocity", velocity13="2")
        reject("anchor", flow_bc1="outlet", flow_bc2="outlet")
        node.setParms(dict(boundary_setup="example", polyfem_bin=""))
        self.assertIsNone(self.mod.run_background(self.kw))
        self.assertFalse(folder.exists())

    def test_switch_saved_runs(self):
        self.solve(simulation="electric", divisions=2)
        electric = self.output.parent
        self.assertIn("Electric potential", self.node.evalParm("live_field"))
        self.node.updateParmStates()
        self.assertTrue(self.node.parm("component").isHidden())
        self.solve(simulation="stokes", transient=1, time_steps=3, tend=.3)
        self.node.updateParmStates()
        self.assertFalse(self.node.parm("component").isHidden())
        self.node.setParms(dict(result_field="pressure", frame_mode="step", result_step=2))
        self.assertIn("Pressure", self.node.evalParm("live_field"))
        self.node.parm("working_dir").set(str(electric))
        self.node.parm("show_results").pressButton()
        self.assertIn("Electric potential", self.node.evalParm("live_field"))
        self.assertEqual(self.node.evalParm("simulation"), "stokes")
        self.assertEqual(self.node.evalParm("result_mode"), "electric")
        self.assertEqual(self.node.evalParm("frame_mode"), "last")

    def test_folder_preservation_and_reopen(self):
        node = self.node
        node.setParms(dict(simulation="electric", divisions=2))
        node.parm("write_inputs").pressButton()
        folder = Path(node.evalParm("working_dir"))
        self.assertFalse(any((folder / "output").iterdir()))
        safe_copy = (folder / "input/params.json").read_bytes()
        self.solve()
        self.assertEqual(folder, self.output.parent)
        original = (self.output / "fields.vtu").read_bytes()
        self.node.parm("result_field").set("electric_field")
        self.node.parm("refresh_results").pressButton()
        self.assertIn("Electric field", self.node.evalParm("live_field"))
        self.solve(simulation="laplace")
        self.assertEqual(self.output.parent.name, folder.name+"_run2")
        self.assertIn("$HIP", node.parm("working_dir").unexpandedString())
        self.assertEqual((folder / "input/params.json").read_bytes(), safe_copy)
        self.assertEqual((folder / "output/fields.vtu").read_bytes(), original)
        self.assertEqual(node.evalParm("result_field"), "auto")
        node.parm("simulation").set("stokes")
        self.assertEqual(node.displayNode().geometry().attribValue("simulation"), "laplace")
        reader = self.reader("solution")
        node.setDisplayFlag(True)
        saved = node.path(), reader.path()
        scene = str(self.root / "fields test.hipnc")
        hou.hipFile.save(scene)
        # Move the HIP and the second run. Ignore absolute paths stored in
        # the CLI's original manifest and the source node's name in Read PVD.
        moved = self.root / "relocated project"
        moved.mkdir()
        shutil.copy2(scene, moved)
        new_run = moved / self.output.parent.relative_to(self.root)
        shutil.copytree(self.output.parent, new_run)
        self.output = new_run / "output"
        hou.hipFile.load(str(moved / Path(scene).name), suppress_save_prompt=True)
        n, reader = map(hou.node, saved)
        self.assertEqual(Path(n.evalParm("working_dir")), new_run)
        self.assertTrue(n.matchesCurrentDefinition())
        self.assertEqual(n.displayNode().geometry().attribValue("simulation"), "laplace")
        self.assertEqual(Path(reader.evalParm("PVD_file")), self.output / "fields.pvd")
        self.assertEqual(reader.path(), n.hdaModule().open_read_pvd({"node": n}).path())
        for name in ("domain.msh", "sidesets.txt"):
            target = self.output.parent / "input" / name
            correct = target.read_bytes()
            target.write_bytes(correct + b" ")
            self.assertFalse(n.hdaModule().view_results({"node": n}))
            self.assertIn(name + " and results do not match", n.evalParm("result_report"))
            target.write_bytes(correct)
        for name, reference, error in (("fields.vtm", "fields.vtu", "Volume data"),
                                       ("fields.pvd", "fields.vtm", "exactly one frame")):
            target = self.output / name
            correct = target.read_text()
            target.write_text(correct.replace(reference, "other." + reference))
            self.assertFalse(n.hdaModule().view_results({"node": n}))
            self.assertIn(error, n.evalParm("result_report"))
            target.write_text(correct)
        self.assertTrue(n.hdaModule().view_results({"node": n}))
        # Swapping params from the first run cannot relabel the second one.
        (self.output.parent / "input/params.json").write_bytes(safe_copy)
        self.assertFalse(n.hdaModule().view_results({"node": n}))
        self.assertIn("do not match", n.evalParm("result_report"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
