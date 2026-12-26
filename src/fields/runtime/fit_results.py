"""Validate OptState's iterates against the saved model, including a separate E check."""


def _fit_variables(out, width):
    rows = []
    with (out / "variables.txt").open(encoding="ascii") as stream:
        for line in stream:
            label, _, data = line.partition(":")
            step = len(rows)
            values = np.array(data.split(), dtype=np.float64)
            if label.strip() != str(step) or len(values) != width or not np.isfinite(values).all():
                raise hou.NodeError(f"Missing or invalid optimizer variables at iteration {step}.")
            rows.append(values)
    if not rows:
        raise hou.NodeError("No optimization iterations were saved.")
    return rows


def _fit_index(points, cells, volume, kind):
    # OptState emits repeated element-local vertices. Establish the original
    # identity once on the undeformed mesh. Never re-match by nearest point
    # after shape changes.
    xyz, order = np.unique(points, axis=0, return_index=True)
    nodes, first, inverse = np.unique(volume["points"], axis=0, return_index=True, return_inverse=True)
    if len(order) != len(points) or not np.array_equal(nodes, xyz):
        raise hou.NodeError("The initial optimization coordinates do not match domain.msh.")
    lookup = np.empty(len(points), dtype=np.int64)
    lookup[order] = first
    original = order[inverse.ravel()]
    keys = _row_keys(original[volume["cells"][kind]])
    if not np.array_equal(np.sort(keys), np.sort(_row_keys(cells))):
        raise hou.NodeError("The initial optimization connectivity does not match domain.msh.")
    return lookup, original


def _fit_measurement(u, points, facets, fit):
    """Exact P1 moments on an edge or triangle, weighted by current measure."""
    area = _surface_measure(points, facets)
    values = u[facets, fit["axis"]]
    n = values.shape[1]

    def second(v):
        return float(np.average((v.sum(axis=1)**2 + np.sum(v*v, axis=1)) / (n*(n+1)), weights=area))

    mean = float(np.average(values.mean(axis=1), weights=area))
    error = second(values - fit["target"])
    rms = math.sqrt(error)
    return dict(mean=mean, mean_square=second(values), rms=rms, relative_rms=rms/abs(fit["target"]),
                objective=error * float(area.sum()) / (fit["area"] * fit["target"]**2))


def _fit_determinants(points, cells):
    dim = cells.shape[1] - 1
    vertices = points[cells, :dim]
    return np.linalg.det(vertices[:, 1:] - vertices[:, :1])


def _fit_geometry(src, record):
    fit, kind = record["fit"], record["cells"]
    mesh = read_msh(str(src / "domain.msh"))
    topology = mesh["cells"][kind]["corners"]
    if fit.get("marker_count"):
        markers = np.loadtxt(src / "measurements.csv", delimiter=",", skiprows=1, ndmin=2)
        if markers.shape != (fit["marker_count"], 7):
            raise hou.NodeError("Invalid point measurements.")
        return mesh["points"], topology, markers
    table = np.loadtxt(src / "sidesets.txt", dtype=np.int64, ndmin=2)
    facets = table[table[:, 0] == fit["surface"], 1:]
    if not len(facets) or np.min(facets) < 0 or np.max(facets) >= len(mesh["points"]):
        raise hou.NodeError("Invalid measured sideset in the saved inputs.")
    return mesh["points"], topology, facets


def _analyze_fit(src, out, record):
    fit, kind = record["fit"], record["cells"]
    shape = record["simulation"] == "fit_shape"
    points, cells, measured = _fit_geometry(src, record)
    active = np.unique(measured) if shape else None
    allowed = np.zeros_like(points, dtype=bool)
    if shape:
        allowed[active, fit["move"]] = True
    history = []
    variables = _fit_variables(out, len(active) if shape else 1)
    if not shape and variables[0][0] != 0:
        raise hou.NodeError("The modulus history must begin at the saved initial guess.")
    if len(variables) - 1 > _read_json(src / "params.json")["solver"]["nonlinear"]["max_iterations"]:
        raise hou.NodeError("There are more iterations than the saved solver settings allow.")
    reference = _fit_determinants(points, cells)
    if (reference <= 0).any() or not np.isfinite(reference).all():
        raise hou.NodeError("Invalid initial element orientation in domain.msh.")
    hashes = {"variables.txt": _digest_file(out / "variables.txt")}
    for step, values in enumerate(variables):
        block = out / f"opt_state_0_iter_{step}.vtm"
        path = Path(_volume_file(str(block), step))
        hashes[block.name], hashes[path.name] = _digest_file(block), _digest_file(path)
        volume = read_vtu(str(path))
        if step == 0:
            lookup, original = _fit_index(points, cells, volume, kind)
            connectivity = volume["cells"][kind]
        coords, displacement = volume["points"], volume["point_data"]["solution"]
        if (not np.array_equal(connectivity, volume["cells"][kind]) or
                coords.shape != (len(original), 3) or displacement.shape != coords.shape or
                not np.isfinite(coords).all() or not np.isfinite(displacement).all()):
            raise hou.NodeError(f"Invalid volume or displacement at iteration {step}.")
        rest, u = coords[lookup], displacement[lookup]
        if (not np.array_equal(rest[original], coords) or not np.array_equal(u[original], displacement)
                or not np.array_equal(rest[~allowed], points[~allowed])):
            raise hou.NodeError(f"Inconsistent node positions or displacements at iteration {step}.")
        stats = (_marker_stats(u, measured, fit) if fit.get("marker_count")
                 else _fit_measurement(u, rest, measured, fit))
        modulus = fit["E"]
        if shape:
            coordinate = rest[active, fit["move"]]
            if not np.allclose(np.sort(coordinate), np.sort(values), rtol=1e-12, atol=1e-14):
                raise hou.NodeError(f"Shape variables and rest mesh disagree at iteration {step}.")
            ratio = _fit_determinants(rest, cells) / reference
            if np.any(ratio <= 0) or not np.isfinite(ratio).all():
                raise hou.NodeError(f"Inverted or degenerate rest element at iteration {step}. "
                                    "Use a smaller target change or a different mesh.")
            stats.update(min_coordinate=float(coordinate.min()), max_coordinate=float(coordinate.max()),
                         min_volume_ratio=float(ratio.min()))
        else:
            modulus *= math.exp(float(values[0]))
            if not math.isfinite(modulus) or modulus <= 0:
                raise hou.NodeError(f"Invalid modulus at iteration {step}.")
            if step == 0:
                initial_u = u
            # With only constant dead tractions and zero Dirichlet values,
            # u(E) = u(E0)*E0/E. Check actual solver output at every step.
            scale = max(float(np.max(np.abs(initial_u))), abs(fit["target"]))
            if not np.allclose(u * (modulus/fit["E"]), initial_u, rtol=1e-7, atol=1e-10*scale):
                raise hou.NodeError(f"Modulus and displacement disagree at iteration {step}.")
        history.append(dict(iteration=step, E=modulus, **stats))
    if any(len(list(out.glob(f"opt_state_0_iter_*.{ext}"))) != len(history) for ext in ("vtm", "vtu")):
        raise hou.NodeError("Iteration blocks do not match variables.txt.")
    first, last = history[0], history[-1]
    if last["objective"] > first["objective"] + 1.e-12 * max(1., first["objective"]):
        raise hou.NodeError("The final objective exceeds the starting value. Inspect the optimization log.")
    estimate = None
    if not shape:
        # Minimize the surface integral of (u(E0)*E0/E - target)^2
        # independently of the optimizer and its stopping criterion.
        cross = first["cross"] if fit.get("marker_count") else first["mean"] * fit["target"]
        if cross <= 0. or first["mean_square"] <= 0.:
            raise hou.NodeError("No finite positive modulus fits this load and target direction.")
        estimate = fit["E"] * first["mean_square"] / cross
        if not math.isclose(last["E"], estimate, rel_tol=1.e-5):
            raise hou.NodeError(f"Fitted E = {last['E']:.7g} disagrees with the independent linear "
                                f"estimate {estimate:.7g}. Check load direction and initial modulus.")
    return dict(schema="polyfem.fit.results.1", files=hashes, history=history, linear_estimate=estimate,
                source=_digest_file(out / "optimization-inputs.json"))


def _fit_hash(path):
    st = path.stat()
    return _input_digest(path, (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))


def _optimization_context(src, out, record, make_collection):
    if make_collection:
        _input_digest.cache_clear()
    status = out / _EXIT_STATUS_FILE
    if not status.is_file() or status.read_text(encoding="ascii").strip() != "0":
        raise hou.NodeError("No successful optimizer exit in this folder. Check Run Status and Show Log. "
                            "Partial iterations cannot be opened as a completed fit.")
    launch = out / "optimization-inputs.json"
    receipt = _read_json(launch) or {}
    if (receipt.get("schema") != "polyfem.fit.launch.1" or
            receipt.get("files") != {f: _fit_hash(src / f) for f in _fit_files(record)}):
        raise hou.NodeError("Saved optimization inputs and launch record do not match.")
    report = out / "optimization.json"
    fresh = not report.exists() and make_collection
    if fresh:
        analysis = _analyze_fit(src, out, record)
        payload = json.dumps(analysis, indent=2, allow_nan=False) + "\n"
        with report.open("x", encoding="utf-8") as handle:
            handle.write(payload)
    summary = _read_json(report) or {}
    if (summary.get("schema") != "polyfem.fit.results.1" or summary.get("source") != _fit_hash(launch)
            or not summary.get("history")):
        raise hou.NodeError("Choose Open Results to verify this optimization, or check its saved files.")
    entries = [(float(i), str(out / f"opt_state_0_iter_{i}.vtm")) for i in range(len(summary["history"]))]
    if _fit_hash(out / "variables.txt") != summary["files"]["variables.txt"]:
        raise hou.NodeError("Optimization variables changed after validation.")
    pvd = out / "fields.pvd"
    if make_collection and not fresh:
        for _, path in entries:
            for f in (Path(path), Path(path).with_suffix(".vtu")):
                if _fit_hash(f) != summary["files"][f.name]:
                    raise hou.NodeError(f"{f.name} changed after validation.")
    if not pvd.exists() and make_collection:
        if not fresh and summary != _analyze_fit(src, out, record):
            raise hou.NodeError("The fit summary no longer matches its iteration data.")
        root = ET.Element("VTKFile", type="Collection", version="0.1", fit_sha256=_fit_hash(report))
        collection = ET.SubElement(root, "Collection")
        for i, (_, path) in enumerate(entries):
            ET.SubElement(collection, "DataSet", timestep=str(i), group="", part="0", file=Path(path).name)
        with pvd.open("xb") as handle:
            ET.ElementTree(root).write(handle, encoding="utf-8", xml_declaration=True)
    if ET.parse(pvd).getroot().get("fit_sha256") != _fit_hash(report):
        raise hou.NodeError("The fit summary changed after validation. Open the original run folder.")
    if read_pvd(str(pvd)) != entries:
        raise hou.NodeError("The PVD collection does not match the optimization iterations.")
    return record["simulation"], "solution", entries


def _fit_summary(node):
    root = _folder(node)
    fit = _read_json(root / "input" / _RECORD)["fit"]
    summary = _read_json(root / "output" / "optimization.json")
    start, end = summary["history"][0], summary["history"][-1]
    if fit["move"] is None:
        description = (f"E   {start['E']:.7g} → {end['E']:.7g}"
                       f"   ·   Linear check {summary['linear_estimate']:.7g}")
    else:
        description = (f"Rest {'XYZ'[fit['move']]}   {end['min_coordinate']:.7g} to {end['max_coordinate']:.7g}"
                       f"\nMin cell ratio   {end['min_volume_ratio']:.5g}")
    if fit.get("marker_count"):
        count = fit["marker_count"]
        measured = f"{count} point{'s' if count != 1 else ''}   ·   Peak error {end['peak_error']:.5g}"
    else:
        measured = f"Mean U{'xyz'[fit['axis']]} {end['mean']:.7g}   ·   Target {fit['target']:.7g}"
    return (f"{description}\n{measured}\nRMS error   {start['rms']:.5g} → {end['rms']:.5g}"
            f"\nIteration {end['iteration']}   ·   {100*end['relative_rms']:.4g}% of target")
