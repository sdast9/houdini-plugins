"""Opt-in residual line search with pressure, constrained dynamics, restart and active contact."""
import json
from pathlib import Path

import test_contact_equilibrium_oracle as contact_case

import hou
import numpy as np

from test_model_oracle_pipeline import BODY_ID, UNIT_TET, check_close, read_json, vectors
from test_simulation_oracle_pipeline import (add_condition, face_prim, msh22_tets,
                                             pipeline_inputs, run_reader)
from test_transient_load_restart import DT, SPLIT, TIMES, new_node, setup


def pressure_fixture(work, binary):
    node, _ = setup(work, binary, lumped=False)
    face = face_prim(node, 1, lambda p: p[0] == 0)
    pressure = add_condition(node, 1, 3, face, 3, "-72*t", (1, 1, 1))
    node.parm("grouptype1_1_3").set(0)
    node.parm("value_1_1_3_1").set(json.dumps("-72*t"))
    method = node.parm("method")
    assert method.menuItems()[:5] == ("Armijo", "RobustArmijo", "Backtracking", "None", "Wolfe")
    method.set("ResidualBacktracking")
    report = node.hdaModule().check_setup(node)
    assert any("open edge" in w for w in report["warnings"]), report
    node.parm("grad_norm").set(1e-10)
    node.parm("first_grad_norm_tol").set(1e-12)
    return node, pressure


def check_inputs(work, pressure):
    inp = work / "input"
    args = read_json(inp / "params.json")
    assert tuple(args["units"][k] for k in ("length", "mass", "time")) == ("m", "kg", "s")
    assert args["time"]["dt"] == DT and args["time"]["integrator"] == "ImplicitEuler"
    assert args["solver"]["nonlinear"]["line_search"]["method"] == "ResidualBacktracking"
    material, = args["materials"]
    assert tuple(material[key] for key in ("id", "type", "E", "nu", "rho")) == (
        BODY_ID, "LinearElasticity", 30000, 0.25, 120)
    entries = args["boundary_conditions"]["pressure_boundary"]
    assert entries == [{"id": pressure, "value": "-72*t"}], entries
    geometry, = args["geometry"]
    points, _ = msh22_tets(inp / geometry["mesh"], count=1)
    side, = geometry["surface_selection"]
    selection = np.loadtxt(inp / side["file"], dtype=int, ndmin=2)
    row, = [row for row in selection if row[0] == pressure]
    assert sorted(points[i] for i in row[1:]) == sorted(UNIT_TET[i] for i in (0, 2, 3))
    assert not args["boundary_conditions"].get("nodal_neumann_boundary")


def expected_states():
    u = v = 0.
    states = [(0., 0.)]
    for t in TIMES[1:]:
        # M_aa=2 kg, K_aa=2000 N/m, F_apex=12 t N. The other DOFs
        # are fixed and the outward area face vector is (-1,0,u)/2.
        predictor = u + DT*v
        next_u = (12*t + 2*predictor/DT**2) / (2000 + 2/DT**2)
        states.append((next_u, (next_u-predictor)/DT**2))
        v = (next_u-u)/DT
        u = next_u
    return states


def check_readback(reader, work, first):
    if first:
        reader.parm("topo_frame").set(int(reader.hdaModule().entry_frame(reader, first)))
    measurements = []
    for n, (u, a) in enumerate(expected_states()):
        if n < first:
            continue
        t = TIMES[n]
        hou.setFrame(reader.hdaModule().entry_frame(reader, n))
        sop = reader.node("OUT_result")
        sop.cook(force=True)
        geo = sop.geometry()
        assert len(geo.points()) == 4, sop.errors()
        point_positions = vectors(geo, "P")
        rows = []
        for vertex in UNIT_TET:
            row, = np.flatnonzero(np.linalg.norm(point_positions - vertex, axis=1) < 1e-9)
            assert int(geo.point(int(row)).attribValue("body_ids")) == BODY_ID
            rows.append(row)
        pressure = vectors(geo, "pressure_forces")[rows]
        expected = np.array([(12*t, 0, -12*t*u) if j in (0, 2, 3) else (0, 0, 0)
                             for j in range(4)])
        solutions = vectors(geo, "solution")[rows]
        e = vectors(geo, "elastic_forces")[rows][3, 0]
        i = vectors(geo, "inertia_forces")[rows][3, 0]
        check_close(f"{work.name} step {n} pressure (N)", pressure, expected, 3e-5)
        check_close(f"{work.name} step {n} displacement (m)", solutions,
                    [(0, 0, 0)] * 3 + [(u, 0, 0)], 3e-8)
        check_close(f"{work.name} step {n} apex elastic and inertia (N)", [e, i],
                    [-2000*u, -2*a], 3e-5)
        check_close(f"{work.name} step {n} apex balance (N)", [e+i+pressure[3, 0]], [0], 3e-5)
        measurements.append({"frame": n, "time_s": t, "pressure_N": pressure.tolist(),
                             "resultant_N": pressure.sum(axis=0).tolist(),
                             "apex_u_m": float(solutions[3, 0]),
                             "apex_elastic_N": float(e), "apex_inertia_N": float(i),
                             "max_abs_pressure_error_N": float(np.max(np.abs(pressure-expected)))})
    (work / "measurements.json").write_text(json.dumps(measurements, indent=2) + "\n")


if __name__ == "__main__":
    root, binary, identity = pipeline_inputs(__doc__)
    full = root / "full"
    node, pressure = pressure_fixture(full, binary)
    reader = run_reader(node, full, binary, identity)
    check_inputs(full, pressure)
    imported = new_node(root / "imported", binary)
    imported.parm("old_input_dir").set(str(full / "input"))
    imported.hdaModule().read_params({"node": imported})
    assert imported.parm("method").evalAsString() == "ResidualBacktracking"
    check_readback(reader, full, 0)

    split = root / "split"
    resumed = new_node(split, binary)
    checkpoint = (full / "output" / f"checkpoint_{SPLIT}.hdf5").resolve(strict=True)
    resumed.setParms({"resume_checkpoint": str(checkpoint), "num_geos": 0})
    reader = run_reader(resumed, split, binary, identity)
    check_readback(reader, split, SPLIT)
    assert read_json(full / "measurements.json")[SPLIT:] == read_json(split / "measurements.json")
    print("PASS continuous and resumed pressure, all measurements agree")

    force = contact_case.contact_force(contact_case.START_GAP + contact_case.MOTION)
    applied = contact_case.APEX_STIFFNESS * contact_case.MOTION - force
    work = root / "contact"
    node, load = contact_case.setup(work, binary, applied)
    node.parm("method").set("ResidualBacktracking")
    reader = run_reader(node, work, binary, identity)
    contact_case.check_export(work, load, applied)
    contact_case.check_readback(reader, work, applied, force)
    assert read_json(work / "input/params.json")["solver"]["nonlinear"]["line_search"]["method"] == "ResidualBacktracking"
    print("PASS constrained active contact equilibrium and force balance")
