"""Two simultaneous follower loads with a nonsymmetric tangent.

A skew clamped P1 tetrahedron has three free apex coordinates. Test open
pressures with and without a rigid plane, then apply an exact rigid coordinate
change. Verify contact onset, release, and an in-contact XML and HDF restart.
Only the fixture requests SparseLU and residual backtracking.
"""

import json
import math

import hou
import numpy as np

from test_model_oracle_pipeline import vectors, read_json, tetrahedron_sop, BODY_ID
from test_transient_load_restart import new_node
from test_simulation_oracle_pipeline import (
    pipeline_inputs,
    run_reader,
    face_prim,
    add_condition,
    msh22_tets,
)

split = 8

base = np.array([[0, 0, 0], [1.25, 0, 0], [0.25, 0.875, 0], [-0.25, 0.125, 1.125]])
faces = [(0, 3, 2), (0, 1, 3)]
dist = 5.0 / 32
plane = np.array([[-0.25 - dist, -2, -2], [-0.25 - dist, 6, -2], [-0.25 - dist, -2, 6]])
h = 1.0 / 8
k = 10000.0
dt = 1 / 16
expressions = ["4320*t*(1-t)", "2184*t*(1-t)*(1+t)"]
E, nu, rho = 30000.0, 0.25, 120.0
lam = E * nu / ((1 + nu) * (1 - 2 * nu))
mu = E / (2 * (1 + nu))


def geometry(rot):
    R = np.eye(3)[[1, 2, 0]] if rot else np.eye(3)
    off = np.array([-0.375, 0.5, 0.75]) if rot else np.zeros(3)
    return base @ R.T + off, plane @ R.T + off, R[:, 0], R


def push(d):
    assert d > 0
    if d >= h:
        return 0.0
    s = d * d
    return k * (4 * d * (s - h * h) * math.log(s / (h * h)) + 2 * (s - h * h) ** 2 / d)


def solution(rot, obs):
    X, tri, n, _ = geometry(rot)
    A = np.column_stack((np.ones(4), X))
    V = np.linalg.det(A) / 6
    assert abs(V - 1.25 * 0.875 * 1.125 / 6) < 1e-14 and V > 0
    g = np.linalg.inv(A)[1:].T
    q = g[3]
    eye = np.eye(3)
    # Only the apex moves. q is the gradient of its scalar basis.
    K = V * (mu * (q @ q) * eye + (lam + mu) * np.outer(q, q))
    # Last column of the consistent mass matrix, including constrained rows.
    m = rho * V / 20
    mass = np.array([m, m, m, 2 * m])
    u = np.zeros(3)
    v = np.zeros(3)
    rows = []
    for step in range(17):
        time = step * dt
        press = [4320 * time * (1 - time), 2184 * time * (1 - time) * (1 + time)]

        def force(du):
            y = X.copy()
            y[3] += du
            out = np.zeros_like(X)
            for (i, j, b), p in zip(faces, press):
                area = 0.5 * np.cross(y[j] - y[i], y[b] - y[i])
                opp = ({0, 1, 2, 3} - {i, j, b}).pop()
                assert area @ (y[opp] - y[i]) < 0
                out[[i, j, b]] += (p / 3) * area
            return out

        # The moving faces have two fixed vertices apiece. Their current area
        # vectors are affine in u. The follower-force Jacobian B is skew.
        p0 = force(np.zeros(3))[3]
        B = np.column_stack([force(axis)[3] - p0 for axis in eye])
        assert np.max(abs(B + B.T)) < 2e-12
        predictor = u + dt * v
        M = K + (2 * m / dt**2) * eye - B
        # Solve M u = b + c n. The gap d then satisfies a scalar equation
        # d = d0 + (n.T @ inv(M) @ n) c(d). Bisect the positive-gap branch.
        free = np.linalg.solve(M, p0 + (2 * m / dt**2) * predictor)
        col = np.linalg.solve(M, n)
        d0 = dist + n @ free
        du = free
        if obs and d0 < h:
            assert 0 < col @ n
            lo, hi = 1e-9, h
            for _ in range(90):
                mid = 0.5 * (lo + hi)
                if mid - d0 < (n @ col) * push(mid):
                    lo = mid
                else:
                    hi = mid
            du = free + col * push(0.5 * (lo + hi))
        a = (du - predictor) / (dt * dt)
        old = v
        v = (du - u) / dt
        u = du
        assert np.max(abs((v - old) / dt - a)) < 1e-12
        sig = lam * (u @ q) * eye + mu * (np.outer(u, q) + np.outer(q, u))
        elastic = -V * g @ sig
        inertia = -mass[:, None] * a
        pressure = force(u)
        contact = np.zeros_like(X)
        d = (X[3] + u - tri[0]) @ n
        assert d > 0
        if obs:
            dists = (X[:3] - tri[0]) @ n
            assert min(dists) > h
            w = np.linalg.lstsq((tri[1:] - tri[0]).T, X[3] + u - tri[0] - n * d, rcond=None)[0]
            assert min(w) > 0 and sum(w) < 1
            contact[3] = push(d) * n
        total = elastic + pressure + inertia + contact
        reaction = -total[:3].sum(0)
        assert np.max(abs(total[3])) < 1e-10
        assert np.max(abs(reaction + pressure.sum(0) + contact[3] - 5 * m * a)) < 1e-10
        motion = np.zeros_like(X)
        motion[3] = u
        rows.append(
            dict(
                step=step,
                distance=float(d),
                solution=motion.tolist(),
                pressure=pressure.tolist(),
                elastic=elastic.tolist(),
                contact=contact.tolist(),
                inertia=inertia.tolist(),
                stress=sig.tolist(),
                reaction=reaction.tolist(),
                obstacle=(-contact[3]).tolist(),
            )
        )
    return dict(
        points=X.tolist(),
        normal=n.tolist(),
        plane=tri.tolist() if obs else [],
        rows=rows,
        active=[r["step"] for r in rows if any(r["obstacle"])],
        max_motion=np.max(abs(np.array([r["solution"][3] for r in rows])), axis=0).tolist(),
        min_gap=min(r["distance"] for r in rows),
    )


def reference():
    control = solution(False, False)
    one = solution(False, True)
    two = solution(True, True)
    R = geometry(True)[-1]
    for a, b in zip(one["rows"], two["rows"]):
        for key in (
            "solution",
            "pressure",
            "elastic",
            "contact",
            "inertia",
            "reaction",
            "obstacle",
            "stress",
        ):
            expected = np.asarray(a[key]) @ R.T
            if key == "stress":
                expected = R @ expected
            np.testing.assert_allclose(b[key], expected, rtol=0, atol=1e-10)
    assert (
        one["active"] == two["active"]
        and 8 in one["active"]
        and 0 not in one["active"]
        and 16 not in one["active"]
    )
    assert min(one["max_motion"]) > 1e-4
    assert one["active"] == list(range(2, 15))
    return dict(free=control, contact=one, rotated=two)


def create(folder, r, hdf, binary):
    sop = tetrahedron_sop(folder.name + "_input", r["points"], [(0, 1, 2, 3)], [(0.0, 0.0, 1.0)])
    node = new_node(folder, binary)
    node.setParms(
        dict(
            mesh_source1="sop",
            sop_path1=sop.path(),
            enable=int(bool(r["plane"])),
            units=1,
            length="m",
            mass="kg",
            time="s",
            quasistatic=0,
            integrator=0,
            end_time_bool=1,
            t0=0,
            tend=1,
            time_inc_bool=1,
            dt=dt,
            use_hdf5=int(hdf),
            lump_mass_matrix=0,
            restart_json=1,
            velocity_fields=1,
            acceleration_fields=1,
            body_ids_fields=1,
            forces_fields=1,
            vis_boundary_only=0,
            sol_at_node=1,
            tensor_values=1,
            checkpoint_measurements=1,
            barrier_mode=2,
            barrier_stiffness=k,
            dhat=h,
            cof=0.0,
            grad_norm=1e-14,
            first_grad_norm_tol=1e-12,
            derivative_along_delta_x_tol=1e-28,
            method="ResidualBacktracking",
        )
    )
    node.parm("solver").set("Eigen::SparseLU")
    mod = node.hdaModule()
    assert mod.load_sop_mesh({"node": node, "script_multiparm_index": "1"})
    assert node.evalParm("num_volumes1") == 1
    node.setParms(
        dict(materials1_1=mod.MATERIAL_TOKENS.index("LinearElasticity"), E1_1=E, nu1_1=nu, rho1_1=rho)
    )
    definitions = []
    for i, indices in enumerate([(0, 1, 2), *faces], 1):
        group = [tuple(r["points"][j]) for j in indices]
        pat = face_prim(node, 1, lambda p: tuple(p) in group)
        val = expressions[i - 2] if i > 1 else [0, 0, 0]
        bid = add_condition(node, 1, i, pat, 3 if i > 1 else 0, val, (1, 1, 1))
        if i > 1:
            node.parm(f"value_1_1_{i}_1").set(json.dumps(val))
        definitions.append((bid, group, val))
    if r["plane"]:
        plane = folder / "plane.obj"
        plane.write_text(
            "".join("v " + " ".join(map(str, row)) + "\n" for row in r["plane"]) + "f 1 2 3\n"
        )
        node.setParms(dict(num_geos=2, geo_int=2, is_obstacle2=1, file_location2=str(plane)))
        node.parm("file_location2").pressButton()
    review = mod.check_setup(node)
    assert not review.get("errors") and any("open edge" in w for w in review["warnings"]), review
    assert len([w for w in review["warnings"] if "open edge" in w]) == 1
    assert all("compare Eigen::SparseLU" not in w for w in review["warnings"])
    (folder / "setup.json").write_text(json.dumps(review, indent=2, default=str) + "\n")
    return node, definitions


def exported(folder, r, defs):
    inp = folder / "input"
    params = read_json(inp / "params.json")
    assert [params["units"][key] for key in ("length", "mass", "time")] == ["m", "kg", "s"]
    cond = params["boundary_conditions"]
    assert cond["dirichlet_boundary"] == [dict(id=defs[0][0], value=[0, 0, 0], dimension=[True] * 3)]
    assert cond["pressure_boundary"] == [dict(id=i, value=val) for i, grp, val in defs[1:]]
    cfg = params["solver"]["nonlinear"]
    assert cfg["line_search"]["method"] == "ResidualBacktracking"
    assert cfg["advanced"]["derivative_along_delta_x_tol"] == 1e-28 and cfg["grad_norm_tol"] == 1e-14
    choice = "Eigen::SparseLU"
    assert params["solver"]["linear"]["solver"] == choice
    assert read_json(folder / "output/run-manifest.json")["solver"]["linear"]["solver"] == choice
    assert not params["solver"]["advanced"]["lump_mass_matrix"]
    assert params["time"]["integrator"] == "ImplicitEuler" and params["time"]["dt"] == dt
    (mat,) = params["materials"]
    assert (mat["type"], mat["E"], mat["nu"], mat["rho"]) == ("LinearElasticity", E, nu, rho)
    assert bool(params["contact"]["enabled"]) == bool(r["plane"])
    if r["plane"]:
        assert params["contact"]["dhat"] == h and params["solver"]["contact"]["barrier_stiffness"] == k
        assert not any(
            params["contact"].get(key, False) for key in ("use_area_weighting", "use_physical_barrier")
        )
        obs = params["geometry"][1]
        assert obs["is_obstacle"]
        xyz = [
            list(map(float, line.split()[1:]))
            for line in (inp / obs["mesh"]).read_text().splitlines()
            if line.startswith("v ")
        ]
        assert xyz == r["plane"]
    mesh = params["geometry"][0]
    pts, _ = msh22_tets(inp / mesh["mesh"], count=1)
    (selection,) = mesh["surface_selection"]
    table = np.loadtxt(inp / selection["file"], dtype=int, ndmin=2)
    assert len(table) == 3
    for bid, group, _ in defs:
        (row,) = [row for row in table if row[0] == bid]
        assert sorted(pts[i] for i in row[1:]) == sorted(group)


def check_reader(reader, work, r, first, sets):
    mod = reader.hdaModule()
    if first:
        reader.parm("topo_frame").set(int(mod.entry_frame(reader, first)))
    curves = mod.force_curves(reader)
    (b,) = [
        i for i, spec in enumerate(sets, 1) if spec.get("body") == BODY_ID and spec.get("sideset") == 1
    ]

    def series(kind, sid):
        assert curves["nodes"][sid] == 3 and curves["unmatched"][sid] == 0
        values = curves[kind][:, curves["sets"].index(sid)]
        assert np.all(np.isnan(values[:first])) and np.all(np.isfinite(values[first:]))
        return values

    support = series("reaction", b)
    if r["plane"]:
        (ob,) = [i for i, spec in enumerate(sets, 1) if spec["kind"] == "obstacle"]
        wall = series("contact", ob)
    rows = []
    worst = {}
    bad = []
    active = []
    minimum = float("inf")
    pts = np.asarray(r["points"])
    for i, ref in enumerate(r["rows"][first:], first):
        hou.setFrame(mod.entry_frame(reader, i))
        out = reader.node("OUT_result")
        out.cook(force=True)
        assert (
            not out.errors() and mod.entry_index(reader) == i and abs(curves["times"][i] - i * dt) < 1e-12
        )
        geo = out.geometry()
        xyz = vectors(geo, "P")
        ids = []
        for vertex in pts:
            (loc,) = np.flatnonzero(np.linalg.norm(xyz - vertex, axis=1) < 1e-9)
            assert geo.point(int(loc)).attribValue("body_ids") == BODY_ID
            ids.append(loc)
        record = {"step": i}

        def compare(field, val, tol=3e-5):
            data = np.asarray(val, float)
            assert np.all(np.isfinite(data))
            target = np.asarray(ref[field], float) if field != "free" else np.zeros(3)
            assert data.shape == target.shape, (field, data.shape, target.shape)
            err = float(np.max(abs(data - target)))
            if err > tol:
                bad.append([i, field, err, tol])
            worst[field] = max(err, worst.get(field, 0))
            record[field] = data.tolist()
            return data

        motion = compare("solution", vectors(geo, "solution")[ids], 3e-8)
        stress = np.stack([vectors(geo, f"cauchy_stress_{j}")[ids] for j in (1, 2, 3)], axis=1)
        assert np.array_equal(stress, stress[[3, 3, 3, 3]])
        compare("stress", stress[3], 0.012)
        total = np.zeros((4, 3))
        for field in ("pressure", "elastic", "inertia", "contact"):
            if field == "contact" and not r["plane"] and geo.findPointAttrib("contact_forces") is None:
                continue
            total += compare(field, vectors(geo, field + "_forces")[ids])
        compare("free", total[3])
        compare("reaction", support[i], 0.002)
        if r["plane"]:
            gap = float((pts[3] + motion[3] - r["plane"][0]) @ np.asarray(r["normal"]))
            assert gap > 0
            minimum = min(gap, minimum)
            compare("obstacle", wall[i], 0.002)
            if np.linalg.norm(record["contact"][3]) > 3e-5:
                active.append(i)
        rows.append(record)
    report = dict(
        worst=worst,
        failures=bad,
        active=active,
        min_gap=minimum if r["plane"] else None,
        expected=[n for n in r["active"] if n >= first],
    )
    (work / "checked.json").write_text(json.dumps(dict(**report, rows=rows), indent=2) + "\n")
    print(work.name, "worst", worst, "misses", len(bad), "active", active, flush=True)
    assert not bad and active == report["expected"], (bad[:6], report["expected"], active)
    return rows


def main():
    refs = reference()
    root, binary, identity = pipeline_inputs(__doc__)
    hou.setFps(16)

    for case in ("free", "contact", "rotated"):
        ref = refs[case]
        last = None
        for fmt in ("xml", "hdf"):
            folder = root / (case + "_" + fmt)
            node, defs = create(folder, ref, fmt == "hdf", binary)
            reader = run_reader(node, folder, binary, identity)
            exported(folder, ref, defs)
            sets = read_json(folder / "input/hda_scene.json")["force_sets"]
            rows = check_reader(reader, folder, ref, 0, sets)
            if last is not None:
                assert rows == last
            last = rows
            later = root / (case + "_" + fmt + "_resume")
            obj = new_node(later, binary)
            checkpoint = (folder / "output" / f"checkpoint_{split}.hdf5").resolve(strict=True)
            obj.setParms(dict(resume_checkpoint=str(checkpoint), num_geos=0))
            reader = run_reader(obj, later, binary, identity)
            assert check_reader(reader, later, ref, split, sets) == rows[split:]
            print("PASS", case, fmt, "uninterrupted, resumed and labelled force curves", flush=True)


if __name__ == "__main__":
    main()
