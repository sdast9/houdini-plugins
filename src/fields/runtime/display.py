"""Viewport setup and results. Raw fields stay on the geometry in solver units."""

_RAMP = np.array([[0.020, 0.045, 0.25], [0.025, 0.26, 0.63], [0.025, 0.62, 0.54],
                  [0.68, 0.83, 0.25], [1.0, 0.38, 0.055]])
_RESULT_LABELS = {"shape_change": "Rest shape change", "solution": "Scalar solution", "velocity": "Speed", "pressure": "Pressure",
                  "temperature": "Temperature", "displacement": "Displacement magnitude",
                  "von_mises": "Von Mises stress", "auxiliary": "Auxiliary field",
                  "solution_gradient": "Gradient magnitude", "pressure_gradient": "Pressure gradient",
                  "temperature_gradient": "Temperature gradient", "electric_field": "Electric field magnitude"}


def _set_float_values(geo, name, values, primitive=False):
    a = np.asarray(values).reshape(len(values), -1)
    attr_type = hou.attribType.Prim if primitive else hou.attribType.Point
    setter = geo.setPrimFloatAttribValuesFromString if primitive else geo.setPointFloatAttribValuesFromString
    geo.addAttrib(attr_type, name, 0.0 if a.shape[1] == 1 else (0.0,) * a.shape[1])
    setter(name, np.ascontiguousarray(a, dtype=np.float32).tobytes())


def _set_int_prims(geo, name, ids):
    geo.addAttrib(hou.attribType.Prim, name, -1)
    geo.setPrimIntAttribValuesFromString(name, np.ascontiguousarray(ids, dtype=np.int32).tobytes())


def _detail(geo, name, value):
    geo.addAttrib(hou.attribType.Global, name, value)
    geo.setGlobalAttribValue(name, value)


def cook_boundaries(sop):
    node, geo = sop.parent(), sop.geometry()
    node.evalParm("refresh_id")
    try:
        mesh = domain(node)
        rows, ids, errors = boundary_plan(node, mesh, strict=False)
        faces = mesh["facets"]
        geo.createPoints(np.ascontiguousarray(mesh["points"], dtype=np.float64))
        planar = mesh["dim"] == 2
        # Keep the boundary primitives first so displayed numbers match the
        # face list, even in a filled 2-D preview.
        width = node.evalParm("band_width") if planar else 0
        if width > 0:
            # Houdini's object selection outline hides plain polylines. One
            # pickable strip per edge keeps the facet numbers stable.
            ends = mesh["points"][faces]
            delta = ends[:, 1] - ends[:, 0]
            normal = delta[:, [1, 0, 2]] * [1, -1, 0]
            normal /= np.linalg.norm(normal, axis=1, keepdims=True)
            width *= np.ptp(mesh["points"], axis=0).max()
            extra = ends + width * normal[:, None, :]
            first = len(mesh["points"]) + 2*np.arange(len(faces))
            geo.createPoints(np.ascontiguousarray(extra.reshape(-1, 3)))
            geo.createPolygons(np.column_stack((faces, first+1, first)).tolist())
        else:
            geo.createPolygons(faces[:, ::-1].tolist(), not planar)
        fill = len(mesh["cells"]) if planar else 0
        if fill:
            geo.createPolygons(mesh["cells"][:, ::-1].tolist())
        n = len(faces)
        colors = np.tile(np.asarray(_UNASSIGNED), (n + fill, 1))
        labels = np.full(n + fill, "", dtype=object)
        for row in rows:
            mask = ids == row["id"]
            colors[:n][mask] = _SIDE_COLORS[(row["id"]-1) % len(_SIDE_COLORS)]
            labels[:n][mask] = row["side_name"]
        _set_float_values(geo, "Cd", colors, primitive=True)
        _set_int_prims(geo, "boundary_face", np.pad(np.arange(n), (0, fill), constant_values=-1))
        _set_int_prims(geo, "sideset", np.pad(ids, (0, fill)))
        _set_int_prims(geo, "physical_tag", np.pad(mesh["groups"], (0, fill), constant_values=-1))
        geo.addAttrib(hou.attribType.Prim, "sideset_name", "")
        geo.setPrimStringAttribValues("sideset_name", labels.tolist())
        _detail(geo, "domain_cells", len(mesh["cells"]))
        _detail(geo, "domain_dimension", mesh["dim"])
        if mesh["uncertain"]:
            errors.append(f"Could not certify {mesh['uncertain']:,} hexahedra. Inspect their Jacobians.")
        if errors:
            raise hou.NodeWarning("\n".join(errors))
    except hou.NodeWarning:
        raise
    except _INPUT_ERRORS as exc:
        raise hou.NodeError(str(exc)) from exc


def _result_faces(mesh, cut):
    kind = next((k for k in ("tet", "hex", "tri", "quad") if k in mesh["cells"]), None)
    if not kind:
        raise hou.NodeError("Volume has no supported cells.")
    if kind in ("tri", "quad"):
        return mesh["cells"][kind]
    points, cells = mesh["points"], mesh["cells"][kind]
    if cut:
        axis, fraction = cut
        center = points[cells, axis].mean(axis=1)
        cells = cells[center <= points[:, axis].min() + fraction*np.ptp(points[:, axis])]
        if not len(cells):
            raise hou.NodeError("Section hides all cells. Increase the cut position.")
    # PolyFEM repeats points for each element. Match coincident corners for
    # culling only, keeping each face's own indices for discontinuous fields.
    _, index = np.unique(points, axis=0, return_inverse=True)
    pattern = np.asarray(_FACETS[kind])
    faces = cells[:, pattern].reshape(-1, pattern.shape[1])
    _, first, counts = np.unique(_row_keys(index.ravel()[faces]), return_index=True, return_counts=True)
    return faces[first[counts == 1]]


def _result_frame(node):
    sim, primary, entries = _result_context(node)
    mode = node.evalParm("frame_mode")
    if mode == "playbar":
        index = int(hou.frame()) - node.evalParm("start_frame")
        index = max(0, min(index, len(entries)-1))
    elif mode == "step":
        index = node.evalParm("result_step")
        if not 0 <= index < len(entries):
            raise hou.NodeError(f"Choose a step in 0–{len(entries)-1}.")
    else:
        index = len(entries)-1
    at_time, path = entries[index]
    volume = _volume_file(path, index)
    if sim in _OPT:
        report = _read_json(_folder(node) / "output" / "optimization.json")
        for f in (Path(path), Path(volume)):
            if _fit_hash(f) != report["files"][f.name]:
                raise hou.NodeError(f"{f.name} changed after validation.")
    mesh = read_mesh_cached(volume)
    data = dict(mesh["point_data"])
    if primary not in data or not len(mesh["points"]) or not np.isfinite(mesh["points"]).all():
        raise hou.NodeError(f"Missing {primary} or invalid result coordinates at step {index}.")
    if sim == "fit_shape":
        initial = Path(_volume_file(entries[0][1], 0))
        if _fit_hash(initial) != report["files"][initial.name]:
            raise hou.NodeError("The initial shape changed after validation.")
        data["shape_change"] = mesh["points"] - read_mesh_cached(str(initial))["points"]
    if sim == "electric" and "solution_gradient" in data:
        data["electric_field"] = -data["solution_gradient"]
    if sim in _FLOW:
        data["v"] = data["velocity"]
    name = node.evalParm("result_field")
    if name == "auto":
        name = primary
    if name not in data or name not in _RESULT_LABELS:
        raise hou.NodeError(f"Field {name!r} is unavailable at step {index}. Choose Primary Field.")
    for key, values in data.items():
        if len(values) != len(mesh["points"]) or not np.isfinite(values).all():
            raise hou.NodeError(f"Invalid or non-finite {key} at step {index}. Inspect the solver log.")
    field = data[name].reshape(len(mesh["points"]), -1)
    component = node.evalParm("component")
    if field.shape[1] == 1:
        values = field[:, 0]
    elif component == "auto" or field.shape[1] != 3:
        values = np.linalg.norm(field, axis=1)
    else:
        values = field[:, "xyz".index(component)]
    return sim, mesh, data, name, values, index, at_time


def _display_label(sim, field):
    if field == "solution":
        if sim in _OPT:
            return "Displacement"
        return {"electric": "Electric potential", "diffusion": "Diffusion field",
                "helmholtz": "Helmholtz solution", "biharmonic": "Biharmonic solution"
                }.get(sim, "Scalar solution")
    return _RESULT_LABELS[field]


def result_menu(kwargs):
    node = kwargs["node"]
    items = ["auto", "Primary Field"]
    try:
        folder = _folder(node)
        sim = _read_json(folder / "input" / _RECORD)["simulation"]
        data = _read_json(folder / "input" / ("state.json" if sim in _OPT else "params.json"))
        fields = data["output"]["paraview"]["fields"]
        items[1] = "Primary · " + _display_label(sim, primary_field(sim))
        if sim == "fit_shape":
            fields.append("shape_change")
        if data["materials"]["type"] == "Electrostatics" and "solution_gradient" in fields:
            fields.append("electric_field")
        for name in fields:
            if name in _RESULT_LABELS:
                items.extend((name, _display_label(sim, name)))
    except _RESULTS_ERRORS:
        pass
    return items


def cook_results(sop):
    node, geo = sop.parent(), sop.geometry()
    node.evalParm("refresh_id")
    try:
        sim, mesh, data, name, values, step, at_time = _result_frame(node)
        cut = node.evalParm("section")
        axis = "xyz".index(cut) if cut in ("x", "y", "z") else 2
        section = cut in ("x", "y", "z") or cut == "auto" and sim == "biharmonic"
        faces = _result_faces(mesh, (axis, node.evalParm("cut_position")) if section else None)
        if not len(faces):
            raise hou.NodeError("The result has no visible exterior faces.")
        ids, indices = np.unique(faces.ravel(), return_inverse=True)
        xyz = mesh["points"][ids]
        if sim in (*_OPT, "thermo") and node.evalParm("deform"):
            xyz += node.evalParm("deform_scale") * data["solution" if sim in _OPT else "displacement"][ids]
        geo.createPoints(np.ascontiguousarray(xyz, dtype=np.float64))
        geo.createPolygons(indices.reshape(faces.shape)[:, ::-1].tolist())
        for key, array in data.items():
            if key in _RESULT_LABELS or key == "v":
                _set_float_values(geo, key, array[ids])
        lo, hi = float(values.min()), float(values.max())
        if node.evalParm("fixed_range"):
            lo, hi = node.parmTuple("limits").eval()
            if not (math.isfinite(lo) and math.isfinite(hi) and hi > lo):
                raise hou.NodeError("Color Range requires finite values with maximum above minimum.")
        normalized = ((values[ids]-lo)/(hi-lo) if hi > lo
                      else np.full(len(ids), 0.5))
        colors = np.column_stack([np.interp(normalized, np.linspace(0, 1, len(column)), column)
                                  for column in _RAMP.T])
        _set_float_values(geo, "Cd", colors)
        _set_float_values(geo, "field_value", values[ids])
        for attr, value in (("field_name", name), ("field_min", float(values.min())),
                            ("field_max", float(values.max())),
                            ("step", step), ("simulation", sim),
                            ("field_dimension", 3 if "tet" in mesh["cells"] or "hex" in mesh["cells"] else 2)):
            _detail(geo, attr, value)
        if sim in _OPT:
            row = _read_json(_folder(node) / "output" / "optimization.json")["history"][step]
            for key, value in row.items():
                _detail(geo, "fit_" + key, value)
        else:
            _detail(geo, "time", float(at_time))
    except _RESULTS_ERRORS as exc:
        raise hou.NodeError(str(exc)) from exc


def field_readout(node):
    if not node.evalParm("view_results"):
        return "Boundary preview"
    sop = node.node("FIELD_RESULTS")
    geo = sop.geometry() if sop else None
    if geo is None or not geo.findGlobalAttrib("field_name"):
        return "Choose Refresh Results to check this run."
    field = geo.attribValue("field_name")
    sim = geo.attribValue("simulation")
    name = _display_label(sim, field)
    if geo.findPointAttrib(field).size() == 3 and node.evalParm("component") != "auto":
        label = name if sim in _OPT else field.replace("_", " ").title()
        name = label + " " + node.evalParm("component").upper()
    if sim in _OPT:
        progress = (f"Iteration {geo.attribValue('step')}   ·   E = {geo.attribValue('fit_E'):.7g}"
                    f"\nRMS error   {geo.attribValue('fit_rms'):.5g}")
    else:
        progress = f"Step {geo.attribValue('step')}  ·  t = {geo.attribValue('time'):.6g}"
    return (f"{_PROBLEMS[sim][1]}  ·  {name}\n"
            f"{progress}\n"
            f"Full field   {geo.attribValue('field_min'):.6g}  to  {geo.attribValue('field_max'):.6g}")


def refresh_mesh(kwargs):
    node = kwargs["node"]
    node.parm("refresh_id").set(node.evalParm("refresh_id")+1)
    node.parm("view_results").set(0)
    node.setDisplayFlag(True)


def view_results(kwargs):
    node = kwargs["node"]
    try:
        clear_caches()
        sim, _, entries = _result_context(node, make_collection=True)
        if sim != node.evalParm("result_mode"):
            # Different simulations need not have the same fields or steps.
            if node.evalParm("result_field") not in result_menu(kwargs)[::2]:
                node.parm("result_field").set("auto")
            if (node.evalParm("frame_mode") == "step"
                    and not 0 <= node.evalParm("result_step") < len(entries)):
                node.parm("frame_mode").set("last")
        node.parm("refresh_id").set(node.evalParm("refresh_id")+1)
        output = node.node("FIELD_RESULTS")
        geo = output.geometry()
        if geo is None or output.errors():
            raise hou.NodeError(" ".join(output.errors()) or "Result geometry could not be loaded.")
        node.parm("view_results").set(1)
        node.setDisplayFlag(True)
        node.parm("result_mode").set(geo.attribValue("simulation"))
        node.parm("result_dimension").set(geo.attribValue("field_dimension"))
        if sim in _OPT:
            node.parm("fit_report").set(_fit_summary(node))
        text = field_readout(node)
        node.parm("result_report").set(text)
        _status(text)
        return True
    except _RESULTS_ERRORS as exc:
        if node.evalParm("result_mode") in _OPT:
            node.parm("fit_report").set("Optimization could not be verified.")
            node.parm("view_results").set(0)
        node.parm("result_report").set(_diagnostic(exc))
        _message(str(exc))
        return False
