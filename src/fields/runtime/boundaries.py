"""Boundary authoring. The same disjoint exterior facets feed preview and export."""

_FLOW = ("stokes", "navier")
_OPT = ("fit_material", "fit_shape")
_AXES = ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax")
_SIDE_COLORS = ((0.05, 0.46, 0.91), (1.0, 0.32, 0.07), (0.13, 0.67, 0.53),
                (0.71, 0.36, 0.89), (0.96, 0.71, 0.14), (0.19, 0.75, 0.90))
_UNASSIGNED = (0.31, 0.36, 0.42)


def _profile(axis, lo, hi):
    x = "xyz"[axis]
    if lo[axis] == 0 and hi[axis] == 1:
        return f"4*{x}*(1-{x})"
    width = hi[axis] - lo[axis]
    return f"(4*({x}-({lo[axis]:.17g}))*(({hi[axis]:.17g})-{x})/({width:.17g})^2)"


def _presets(node, mesh):
    sim = node.evalParm("simulation")
    if sim in _OPT:
        name = ("Loaded end" if sim == "fit_material" and node.evalParm("measure_source") == "points"
                else "Measured end")
        return [dict(side_name="Fixed end", region="xmin", fit_bc="fixed", measure=0),
                dict(side_name=name, region="xmax", fit_bc="traction", measure=1,
                     traction=node.parmTuple("fit_load").eval())]
    if sim == "biharmonic":
        return [dict(side_name="Perimeter", region="all", scalar_bc="value", value="0")]
    if sim == "thermo":
        return [dict(side_name="Fixed end", region="xmin", support="fixed", temp_bc="value",
                     temperature=node.evalParm("cold")),
                dict(side_name="Heated end", region="xmax", support="free", temp_bc="value",
                     temperature=node.evalParm("hot"))]
    if sim in _FLOW:
        peak = node.evalParm("speed")
        lo, hi = mesh["points"].min(axis=0), mesh["points"].max(axis=0)
        if node.evalParm("flow_example") == "shear":
            vx = f"({peak})*(y-({lo[1]:.17g}))/({hi[1]-lo[1]:.17g})"
            return [dict(side_name="Simple shear", region="all", flow_bc="velocity",
                         velocity=(vx, "0", "0"))]
        shape = "*".join(_profile(i, lo, hi) for i in range(1, mesh["dim"]))
        return [dict(side_name="Inlet", region="xmin", flow_bc="velocity",
                     velocity=(shape if peak == "1" else f"({peak})*{shape}", "0", "0")),
                dict(side_name="Outlet", region="xmax", flow_bc="outlet"),
                dict(side_name="Walls", region="rest", flow_bc="wall")]
    return [dict(side_name="Left", region="xmin", scalar_bc="value", value=node.evalParm("left")),
            dict(side_name="Right", region="xmax", scalar_bc="value", value=node.evalParm("right"))]


def _side_rows(node, mesh):
    if node.evalParm("boundary_setup") == "example":
        return _presets(node, mesh)
    rows = []
    for i in range(1, node.evalParm("sidesets") + 1):
        if not node.evalParm(f"enabled{i}"):
            continue
        row = {"index": i}
        for key in ("side_name", "region", "tag", "group", "faces", "scalar_bc", "value",
                    "flow_bc", "temp_bc", "temperature", "support", "fit_bc", "measure"):
            row[key] = node.evalParm(f"{key}{i}")
        for key in ("box_min", "box_max", "velocity", "motion", "traction"):
            row[key] = node.parmTuple(f"{key}{i}").eval()
        rows.append(row)
    return rows


def _face_list(text, length):
    mask = np.zeros(length, dtype=bool)
    for token in text.replace(",", " ").split():
        if not re.fullmatch(r"\d+(-\d+)?", token):
            raise hou.NodeError(f"Expected face numbers or ranges such as 0-3 8, got {token!r}.")
        ends = token.split("-")
        lo, hi = int(ends[0]), int(ends[-1])
        if hi < lo or hi >= length:
            raise hou.NodeError(f"Face range {token} is outside 0–{length-1} or reversed.")
        mask[lo:hi+1] = True
    return mask


def _selection(mesh, row, assigned):
    points, facets = mesh["points"], mesh["facets"]
    region = row["region"]
    if region == "rest":
        return assigned == 0
    if region == "all":
        return np.ones(len(facets), dtype=bool)
    if region in _AXES:
        axis, upper = divmod(_AXES.index(region), 2)
        if axis >= mesh["dim"]:
            raise hou.NodeError("Choose X or Y for a 2D edge.")
        coord = points[:, axis]
        end = coord.max() if upper else coord.min()
        tol = np.ptp(coord) * 1e-6
        return (np.abs(coord[facets] - end) <= tol).all(axis=1)
    if region == "tag":
        if row["tag"] < 0 or (mesh["groups"] < 0).all():
            raise hou.NodeError("No matching Gmsh boundary groups. Choose a tagged file or another selection.")
        return mesh["groups"] == row["tag"]
    if region == "group":
        geo = mesh["geo"]
        name = row["group"].strip()
        group = geo.findPointGroup(name) if geo is not None and name else None
        if group is None:
            raise hou.NodeError(f"Point group {name!r} not found on the Source SOP.")
        chosen = np.zeros(len(points), dtype=bool)
        chosen[[p.number() for p in group.points()]] = True
        return chosen[facets].all(axis=1)
    if region == "box":
        dim = mesh["dim"]
        lo, hi = np.array(row["box_min"])[:dim], np.array(row["box_max"])[:dim]
        if not np.isfinite([lo, hi]).all() or np.any(lo > hi):
            raise hou.NodeError("Use finite Box Min and Box Max in increasing order.")
        center = points[facets, :dim].mean(axis=1)
        return ((center >= lo) & (center <= hi)).all(axis=1)
    if region == "faces":
        return _face_list(row["faces"], len(facets))
    raise hou.NodeError("Choose a supported boundary selection.")


def boundary_plan(node, mesh, strict=True):
    rows = _side_rows(node, mesh)
    ids = np.zeros(len(mesh["facets"]), dtype=np.int32)
    errors = []
    for i, row in enumerate(rows, 1):
        row["id"] = row.get("index", i)
        row["side_name"] = row["side_name"].strip() or f"Sideset {row['id']}"
        label = f"#{row['id']} {row['side_name']}"
        try:
            if row["region"] == "rest" and i != len(rows):
                raise hou.NodeError("Put Remaining Boundary last.")
            mask = _selection(mesh, row, ids)
            if not mask.any():
                raise hou.NodeError("No exterior faces or edges matched. Check the highlighted domain.")
            overlaps = np.unique(ids[mask & (ids > 0)])
            if len(overlaps):
                raise hou.NodeError(f"Overlaps sideset #{overlaps[0]}. Assign each face or edge once.")
            ids[mask] = row["id"]
            row["count"] = int(mask.sum())
        except hou.NodeError as exc:
            errors.append(f"{label} — {exc}")
    if not rows:
        errors.append("Add an enabled sideset or use the example boundaries.")
    if errors and strict:
        raise hou.NodeError("\n".join(errors))
    return rows, ids, errors


def edit_boundaries(kwargs):
    """Expand the example into editable controls without changing the simulation."""
    node = kwargs["node"]
    try:
        rows = _presets(node, domain(node))
    except _INPUT_ERRORS as exc:
        return _message(str(exc))
    if node.evalParm("sidesets") and hou.isUIAvailable():
        if hou.ui.displayMessage("Replace the custom sidesets with this example?",
                                 buttons=("Replace", "Cancel"), default_choice=1, close_choice=1):
            return
    with hou.undos.group("Edit PolyFEM example boundaries"):
        node.parm("sidesets").set(0)
        node.parm("sidesets").set(len(rows))
        for i, row in enumerate(rows, 1):
            for key, value in row.items():
                name = f"{key}{i}"
                if isinstance(value, tuple):
                    node.parmTuple(name).set(value)
                else:
                    node.parm(name).set(value)
        node.parm("boundary_setup").set("custom")
        node.parm("view_results").set(0)


def pick_faces(kwargs):
    """Pick only primitives of our indexed boundary SOP. Ignore the 2D fill."""
    node = kwargs["node"]
    if not hou.isUIAvailable():
        return _message("Enter zero-based boundary numbers in Faces, or use Pick in a Scene View.")
    viewer = hou.ui.paneTabOfType(hou.paneTabType.SceneViewer)
    if not viewer:
        return _message("Open a Scene View to pick boundary faces.")
    i = kwargs["script_multiparm_index"]
    old_path, old_view = viewer.pwd(), node.evalParm("view_results")
    sop = node.node("BOUNDARIES")
    try:
        node.parm("view_results").set(0)
        viewer.setPwd(node)
        viewer.setCurrentNode(sop)
        selected = viewer.selectGeometry(
            prompt="Pick boundary faces or edges, then press Enter",
            geometry_types=(hou.geometryType.Primitives,), use_existing_selection=False,
            allow_obj_sel=False, allow_other_sops=False)
        if not selected or len(selected.nodes()) != 1 or selected.nodes()[0] not in (sop, node.displayNode()):
            return _message("Select faces or edges on the Fields & Flow boundary preview.")
        geo = selected.nodes()[0].geometry()
        numbers = sorted({p.intAttribValue("boundary_face")
                          for p in selected.selections()[0].prims(geo)} - {-1})
        if not numbers:
            return _message("Select exterior edges or faces. The 2D interior is for context.")
        with hou.undos.group("Pick PolyFEM sideset"):
            node.parm(f"faces{i}").set(" ".join(map(str, numbers)))
            node.parm(f"region{i}").set("faces")
    except hou.OperationInterrupted:
        pass
    finally:
        viewer.setPwd(old_path)
        node.parm("view_results").set(old_view)
