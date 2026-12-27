"""Open follower pressure, first contact, release and an in-contact restart.

Use the same command-line options as test_simulation_oracle_pipeline.py.
Only the test scene changes the two stopping criteria.
"""
import json
import math

import hou
import numpy as np

from test_model_oracle_pipeline import BODY_ID, UNIT_TET, read_json, vectors
from test_simulation_oracle_pipeline import pipeline_inputs, run_reader
from test_transient_load_restart import new_node
from test_residual_mechanics import pressure_fixture


GAP = 5 / 32
DHAT = 1 / 8
STIFFNESS = 10000.
END = 16
DT = 1 / END
SPLIT = 8
PRESSURE = "4320*t*(1-t)"


def contact(distance):
    """One unweighted point/face pair. Differentiate -k (s-h)^2 ln(s/h)."""
    if distance >= DHAT:
        return 0.
    assert distance > 0
    s, h = distance**2, DHAT**2
    return STIFFNESS * (4*distance*(s-h)*math.log(s/h) + 2*(s-h)**2/distance)


def reference():
    # Only the apex x DOF is free. The inclined face pressure on each
    # loaded vertex is P*(-1, 0, u)/6. The elastic force is -G*V*u.
    # Consistent P1 mass gives 2 kg on the diagonal, 1 kg off-diagonal.
    u = v = 0.
    samples = []
    for i in range(END + 1):
        t = i * DT
        f = 720 * t * (1 - t)
        predictor = u + v * DT

        def residual(x):
            return 2000*x + 2*(x-predictor)/DT**2 + f - contact(GAP+x)

        lo, hi = -GAP + 1e-8, 1.
        assert residual(lo) < 0 < residual(hi)
        for _ in range(120):
            mid = (lo + hi) * .5
            if residual(mid) < 0:
                lo = mid
            else:
                hi = mid
        x = (lo + hi) * .5 if i else 0.
        assert abs(residual(x)) < 1e-11
        v = (x - u) / DT
        u = x
        a = (u - predictor) / DT**2
        c = contact(GAP + u)
        support = -2000*u + 2*f + 3*a
        assert abs(support - 3*f + c - 5*a) < 1e-10
        samples.append(dict(displacement=u, contact=c, pressure=[-f, 0, f*u],
                            elastic=-2000*u, inertia=-2*a, shear=12000*u, base=support))
    assert [i for i, r in enumerate(samples) if r["contact"] > 0] == list(range(2, 15))
    return samples


def setup(folder, binary, hdf):
    node, pressure = pressure_fixture(folder, binary)
    triangle = folder / "plane.obj"
    triangle.write_text("v -0.15625 -2 -2\nv -0.15625 6 -2\nv -0.15625 -2 6\nf 1 2 3\n")
    node.setParms(dict(enable=1, barrier_mode=2, barrier_stiffness=STIFFNESS,
                       dhat=DHAT, cof=0., use_hdf5=int(hdf), checkpoint_measurements=1,
                       tensor_values=1, dt=DT, tend=1., value_1_1_3_1=json.dumps(PRESSURE),
                       num_geos=2, geo_int=2, is_obstacle2=1, file_location2=str(triangle)))
    node.parm("file_location2").pressButton()
    # The slope test is an independent stopping criterion for Newton.
    node.setParms(dict(derivative_along_delta_x_tol=1e-28, grad_norm=1e-14))
    return node, pressure


def verify_setup(folder, pressure):
    cfg = read_json(folder / "input/params.json")
    assert tuple(cfg["units"][k] for k in ("length", "mass", "time")) == ("m", "kg", "s")
    solver = cfg["solver"]
    nl = solver["nonlinear"]
    assert nl["line_search"]["method"] == "ResidualBacktracking"
    assert nl["advanced"]["derivative_along_delta_x_tol"] == 1e-28
    assert nl["grad_norm_tol"] == 1e-14
    assert cfg["boundary_conditions"]["pressure_boundary"] == [{"id": pressure, "value": PRESSURE}]
    assert cfg["contact"]["enabled"] and cfg["contact"]["dhat"] == DHAT
    assert solver["contact"]["barrier_stiffness"] == STIFFNESS
    for opt in ("use_area_weighting", "use_physical_barrier"):
        assert not cfg["contact"].get(opt, False)
    assert cfg["time"]["dt"] == DT and cfg["time"]["integrator"] == "ImplicitEuler"
    assert cfg["geometry"][1]["is_obstacle"]
    material, = cfg["materials"]
    assert (material["E"], material["nu"], material["rho"]) == (30000, .25, 120)


def validate(reader, work, first, sets, expected):
    mod = reader.hdaModule()
    if first:
        reader.parm("topo_frame").set(int(mod.entry_frame(reader, first)))
    curves = mod.force_curves(reader)
    base, = [i for i, k in enumerate(sets, 1) if k.get("body") == BODY_ID and k.get("sideset") == 1]
    obstacle, = [i for i, k in enumerate(sets, 1) if k["kind"] == "obstacle"]
    assert curves["nodes"][base] == curves["nodes"][obstacle] == 3
    assert curves["unmatched"][base] == curves["unmatched"][obstacle] == 0
    reactions = curves["reaction"][:, curves["sets"].index(base)]
    contacts = curves["contact"][:, curves["sets"].index(obstacle)]
    assert np.all(np.isnan(reactions[:first])) and np.all(np.isnan(contacts[:first]))
    rows = []
    worst = {}
    for i in range(first, END + 1):
        ref = expected[i]
        hou.setFrame(mod.entry_frame(reader, i))
        sop = reader.node("OUT_result")
        sop.cook(force=True)
        geo = sop.geometry()
        assert not sop.errors() and mod.entry_index(reader) == i
        assert abs(curves["times"][i] - i*DT) < 1e-12
        pts = vectors(geo, "P")
        ids = []
        for pos in UNIT_TET:
            vertex, = np.flatnonzero(np.linalg.norm(pts - pos, axis=1) < 1e-9)
            assert geo.point(int(vertex)).attribValue("body_ids") == BODY_ID
            ids.append(vertex)

        def check(label, actual, target, atol=3e-5):
            actual = np.asarray(actual, float)
            assert np.all(np.isfinite(actual)), (work, i, label)
            np.testing.assert_allclose(actual, target, rtol=0, atol=atol,
                                       err_msg=f"{work.name} step {i} {label}")
            worst[label] = max(worst.get(label, 0), float(np.max(np.abs(actual - target))))
            return actual.tolist()

        row = {}
        zero = [0., 0., 0.]
        motion = vectors(geo, "solution")[ids]
        assert GAP + motion[3, 0] > 0
        row["displacement"] = check("displacement", motion, [zero]*3 + [[ref["displacement"], 0, 0]], 3e-8)
        p = ref["pressure"]
        row["pressure"] = check("pressure", vectors(geo, "pressure_forces")[ids], [p, zero, p, p])
        for term in ("elastic", "contact", "inertia"):
            row[term] = check(term, vectors(geo, term + "_forces")[ids[3]], [ref[term], 0, 0])
        force = row["pressure"][3][0] + sum(row[term][0] for term in ("elastic", "contact", "inertia"))
        check("apex_balance", force, 0.)
        row["stress"] = check("shear", vectors(geo, "cauchy_stress_3")[ids[3], 0], ref["shear"], .012)
        row["base"] = check("base", reactions[i, 0], ref["base"], 2e-3)
        row["obstacle"] = check("obstacle", contacts[i], [-ref["contact"], 0, 0], 2e-3)
        rows.append(row)
    assert [i for i, r in enumerate(rows, first) if r["contact"][0] > 3e-5] == list(range(max(first, 2), 15))
    (work / "measurements.json").write_text(json.dumps(dict(worst=worst, samples=rows), indent=2) + "\n")
    print("Maximum errors", work.name, worst, flush=True)
    return rows


def main():
    expected = reference()
    root, binary, identity = pipeline_inputs(__doc__)
    hou.setFps(16)
    previous = None
    for fmt in ("xml", "hdf"):
        full = root / (fmt + "_run")
        node, pressure = setup(full, binary, fmt == "hdf")
        reader = run_reader(node, full, binary, identity)
        verify_setup(full, pressure)
        sets = read_json(full / "input/hda_scene.json")["force_sets"]
        samples = validate(reader, full, 0, sets, expected)
        if previous is not None:
            assert previous == samples
        previous = samples
        later = root / (fmt + "_resumed")
        obj = new_node(later, binary)
        checkpoint = (full / "output" / f"checkpoint_{SPLIT}.hdf5").resolve(strict=True)
        obj.setParms(dict(resume_checkpoint=str(checkpoint), num_geos=0))
        reader = run_reader(obj, later, binary, identity)
        assert validate(reader, later, SPLIT, sets, expected) == samples[SPLIT:]
        print("PASS", fmt, "continuous and resumed pressure, contact, release and measurements", flush=True)


if __name__ == "__main__":
    main()
