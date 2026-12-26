"""Strict, isolated forward solves. Parse original element connectivity before interpreting nodal data."""
def ib_inputs(study, case, physical, folder):
    mesh = study.mesh
    dest = folder/"input"
    dest.mkdir(parents=True, exist_ok=False)
    (folder/"output").mkdir()
    mesh.write(dest, study.materials.tags)
    mask = case.sides > 0
    np.savetxt(dest/"sidesets.txt", np.c_[case.sides[mask], mesh.facets[mask]], fmt="%d")
    bc, vals = case.boundary(physical, dest)
    material = study.materials.render(physical, dest)
    scale = float(mesh.span.max())
    settings = dict(linear=dict(solver="Eigen::SparseLU"),
                    advanced=dict(characteristic_length=scale, characteristic_force_density=1.))
    if case.follow:
        settings["nonlinear"] = dict(line_search=dict(method="ResidualBacktracking"))
    fields = ["solution", "elastic_forces", "body_ids"]
    if "neumann_boundary" in bc:
        fields.append("body_forces")
    if case.follow:
        fields.append("pressure_forces")
    state = dict(geometry=[dict(mesh="domain.msh", volume_selection="volumes.txt",
                                surface_selection=[dict(file="sidesets.txt")])],
                 materials=material, boundary_conditions=bc, solver=settings,
                 space=dict(discr_order=1, advanced=dict(quadrature_order=4, n_boundary_samples=4,
                                                         bc_method="sample")),
                 output=dict(directory="../output/", paraview=dict(file_name="../output/solution.pvd",
                             high_order_mesh=True, volume=True, surface=False, fields=fields,
                             options=dict(use_hdf5=False, forces=True, nodes=False, body_ids=True))))
    if (dest/"controlled_nodes.txt").is_file():
        state["geometry"][0]["point_selection"] = [dict(file="controlled_nodes.txt")]
    ib_save(dest/"params.json", state)
    return vals


def ib_read_prediction(study, case, physical, folder, vals):
    m = study.mesh
    data = read_vtu(str(folder/"output"/"solution.vtu"))
    xyz, order = np.unique(m.x, axis=0, return_index=True)
    loc, first, inv = np.unique(data["points"], axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    if not np.array_equal(xyz, loc):
        raise IBSolveError("The solver output does not match the input mesh coordinates.")
    lookup = np.empty(m.n, dtype=np.int64)
    lookup[order] = first
    vertices = order[inv]
    family = "tet" if m.d == 3 else "tri"
    cells = data["cells"][family]
    keys = ib_face_keys(vertices[cells])
    original = ib_face_keys(m.c)
    a, b = np.argsort(original), np.argsort(keys)
    if not np.array_equal(original[a], keys[b]):
        raise IBSolveError("The solver output does not match the input connectivity.")
    fields = data["point_data"]
    if "body_ids" not in fields or not np.all(
            fields["body_ids"].ravel()[cells[b]] == study.materials.tags[a, None]):
        raise IBSolveError("PolyFEM body IDs differ from the selected material regions.")

    def vector(name):
        if name not in fields:
            raise IBSolveError(f"Missing {name}. Use a PolyFEM build with nodal force export.")
        raw = fields[name]
        if raw.ndim != 2 or raw.shape[1] not in (m.d, 3) or not np.isfinite(raw).all():
            raise IBSolveError(f"Invalid {name} values.")
        values = raw[lookup]
        if not np.allclose(values[vertices], raw, rtol=1.e-8, atol=1.e-12):
            raise IBSolveError(f"Inconsistent copies of nodal {name}.")
        return np.pad(values, ((0, 0), (0, 3-values.shape[1])))

    u = vector("solution")
    elastic = vector("elastic_forces")
    f = m.gradients(u)
    j = np.linalg.det(f)
    if not np.isfinite(j).all() or j.min() <= 1.e-8:
        raise IBSolveError(f"{case.name} has a collapsed or inverted element (minimum J {j.min():g}).")
    reaction, balance = case.reactions(u, elastic, vals, study.settings["equilibrium"],
                                       vector("pressure_forces") if case.follow else None)
    return dict(u=u, F=f, jacobian=j, reaction=reaction, balance=balance,
                amplitude=physical.get(case.name+".load", case.amplitude))


def ib_solve(study, case, physical, folder, binary, cancel=None):
    vals = ib_inputs(study, case, physical, folder)
    threads = str(study.settings["threads"])
    args = [str(binary), "-j", "params.json", "--max_threads", threads, "-o", "../output/"]
    env = dict(os.environ, OMP_NUM_THREADS=threads, VECLIB_MAXIMUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads)
    start = time.monotonic()
    with (folder/"solver.log").open("x", encoding="utf-8") as log:
        proc = subprocess.Popen(args, cwd=folder/"input", env=env, stdout=log,
                                stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                if cancel is not None and cancel.exists():
                    raise IBStopped("Cancelled. Earlier fits and the best evaluated parameters are preserved.")
                if time.monotonic()-start > study.settings["timeout"]:
                    raise IBSolveError(f"{case.name} exceeded the per-solve time limit.")
                try:
                    proc.wait(.1)
                except subprocess.TimeoutExpired:
                    pass
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(3.)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    if proc.returncode:
        with (folder/"solver.log").open("rb") as log:
            log.seek(max(0, log.seek(0, 2)-4096))
            lines = log.read().decode("utf-8", "replace").strip().splitlines()
        raise IBSolveError(f"{case.name} solver exited {proc.returncode}. " + " ".join(lines[-2:])[-420:])
    try:
        return ib_read_prediction(study, case, physical, folder, vals)
    except (OSError, KeyError, IndexError, ValueError, FloatingPointError) as exc:
        raise IBSolveError(f"{case.name} could not read the exported state. {exc}") from exc
