"""Strict, isolated forward solves. Parse original element connectivity before interpreting nodal data."""
import xml.etree.ElementTree as ET


def ib_inputs(study, case, physical, folder):
    mesh = study.mesh
    dest = folder/"input"
    dest.mkdir(parents=True, exist_ok=False)
    (folder/"output").mkdir()
    mesh.write(dest, study.materials.tags)
    mask = case.sides > 0
    np.savetxt(dest/"sidesets.txt", np.c_[case.sides[mask], mesh.facets[mask]], fmt="%d")
    steps = study.settings["load_steps"]
    bc, vals = case.boundary(physical, dest, incremental=steps > 1)
    material = study.materials.render(physical, dest)
    scale = float(mesh.span.max())
    # With unit density the L2 gradient scales as stress * length**(d/2-1).
    # PolyFEM multiplies its threshold by F0 * length**(d/2). Use a physical
    # reference stress over one span so changing mesh or stress units is neutral.
    density = .01 * study.materials.stress_scale(physical) / scale
    settings = dict(linear=dict(solver="Eigen::SparseLU"),
                    advanced=dict(characteristic_length=scale, characteristic_force_density=density))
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
    if steps > 1:
        # All control types share a normalized pseudo-time. No inertia or cross-case history.
        state["time"] = dict(quasistatic=True, tend=1., time_steps=steps)

        def ramp(v):
            return f"{v:.17g}*t" if v else 0.

        for key, entries in bc.items():
            if key.endswith("_boundary"):
                for condition in entries:
                    value = condition["value"]
                    condition["value"] = [ramp(x) for x in value] if isinstance(value, list) else ramp(value)
    if case.probe:
        case.probe.export(state, dest, vals[0])
    ib_save(dest/"params.json", state)
    return vals


def ib_read_prediction(study, case, physical, folder, vals, file="solution.vtu"):
    m = study.mesh
    data = read_vtu(str(folder/"output"/file))
    if case.probe:
        data, tool = case.probe.split(data, vals[0])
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
    contact = vector("contact_forces") if case.probe else None
    extra = (case.probe.verify(case, vals[0], u, contact, tool, study.settings["equilibrium"],
                               unloaded=not any(np.any(v) for v in vals))
             if case.probe else {})
    reaction, balance = case.reactions(u, elastic, vals, study.settings["equilibrium"],
                                       vector("pressure_forces") if case.follow else None,
                                       study.materials.stress_scale(physical), contact)
    return dict(u=u, F=f, jacobian=j, reaction=reaction, balance=balance,
                amplitude=physical.get(case.name+".load", case.amplitude), **extra)


def ib_read_ramp(study, case, physical, folder, vals, cancel=None, preview=False):
    """Admit only a complete load path. Check the actual equilibrium at every applied fraction."""
    output = folder/"output"
    steps = study.settings["load_steps"]
    collection = output/"solution.pvd"
    datasets = ET.parse(collection).findall("./Collection/DataSet")
    if len(datasets) != steps+1:
        raise IBSolveError(f"{case.name} missing equilibrium steps in the PVD collection.")
    checks, frames = [], []
    if preview and case.probe and len(study.mesh.facets) <= 30000:
        # Bound preview data independently of the number of increments. Always use actual solved states.
        budget = min(24, 120000//(len(study.mesh.facets)+study.mesh.n))
        keep = set(np.linspace(0, steps, min(steps+1, budget), dtype=int)) if budget >= 2 else set()
    else:
        keep = set()
    for i, item in enumerate(datasets):
        if cancel is not None and cancel.exists():
            raise IBStopped("Cancelled while checking the load increments.")
        fraction = i/steps
        if (item.get("file") not in (f"step_{i}.vtm", f"step_{i}.vtu") or
                not math.isclose(float(item.attrib["timestep"]), fraction, abs_tol=5.1e-7)):
            raise IBSolveError(f"{case.name} unexpected output at load increment {i} of {steps}.")
        try:
            state = ib_read_prediction(study, case, physical, folder, [fraction*v for v in vals], f"step_{i}.vtu")
        except IBSolveError as exc:
            raise IBSolveError(f"Load increment {i}/{steps}. {exc}") from exc
        if i in keep and i != steps:
            frames.append((i, state["u"], state["contact_force"]))
        checks.append(dict(case=case.name, increment=i, fraction=fraction, force_balance=state["balance"],
                           min_J=float(state["jacobian"].min()), max_J=float(state["jacobian"].max()),
                           max_displacement=float(np.linalg.norm(state["u"], axis=1).max()),
                           **state.get("contact", {})))
    state["increments"] = checks
    if frames:
        state["preview_path"] = frames
    shutil.copyfile(output/f"step_{steps}.vtu", output/"solution.vtu")
    shutil.copyfile(collection, output/"load_path.pvd")
    return state


def ib_solve(study, case, physical, folder, binary, cancel=None, preview=False):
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
                    hint = (" Try 4 Load Increments for difficult static loads." if study.settings["load_steps"] == 1
                            else " Inspect the increment log before increasing the time limit.")
                    raise IBSolveError(f"{case.name} exceeded the per-solve time limit."+hint)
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
        if study.settings["load_steps"] > 1:
            return ib_read_ramp(study, case, physical, folder, vals, cancel, preview)
        return ib_read_prediction(study, case, physical, folder, vals)
    except (OSError, KeyError, IndexError, ValueError, FloatingPointError, ET.ParseError) as exc:
        raise IBSolveError(f"{case.name} could not read the exported state. {exc}") from exc
