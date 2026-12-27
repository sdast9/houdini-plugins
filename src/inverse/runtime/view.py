"""Keep exported cells and physical attributes separate from all display-only geometry."""
_IB_COLORS = np.array([[.02,.085,.26],[.028,.27,.58],[.035,.64,.52],[.7,.82,.26],[1.,.34,.05]])


def ib_float_attr(geo, name, v, prim=False):
    a = np.asarray(v).reshape(len(v), -1)
    target = hou.attribType.Prim if prim else hou.attribType.Point
    setter = geo.setPrimFloatAttribValuesFromString if prim else geo.setPointFloatAttribValuesFromString
    geo.addAttrib(target, name, 0. if a.shape[1]==1 else (0.,)*a.shape[1])
    setter(name, np.ascontiguousarray(a, dtype=np.float32).tobytes())


def ib_int_attr(geo, name, v):
    geo.addAttrib(hou.attribType.Prim, name, -1)
    geo.setPrimIntAttribValuesFromString(name, np.ascontiguousarray(v, dtype=np.int32).tobytes())


def ib_detail(geo, name, value):
    geo.addAttrib(hou.attribType.Global, name, value)
    geo.setGlobalAttribValue(name, value)


def ib_palette(v, lo, hi):
    t = np.clip((v-lo)/(hi-lo), 0, 1) if hi > lo else np.full(len(v), .5)
    return np.column_stack([np.interp(t, np.linspace(0.,1.,len(col)), col) for col in _IB_COLORS.T])


@lru_cache(maxsize=2)
def ib_view_data(root, number, fingerprint, case_digest, materials_digest, input_stamp):
    record, study = ib_restore(root)
    with np.load(root/"material.npz", allow_pickle=False) as f:
        attrs = {k:f[k] for k in f.files}
    with np.load(root/"best"/f"case_{number:03}"/"state.npz", allow_pickle=False) as f:
        state = {k:f[k] for k in f.files}
    return study, attrs, state


def ib_current(node, saved):
    j = node.evalParm("view_case")
    if saved:
        root, data, status = ib_finished(node, check=False)
        entry, case_path = ib_case_result(node, root, data)
        ib_require(ib_file_sha(case_path/"state.npz") == entry["state_digest"] and
                   ib_file_sha(root/"material.npz") == data["material_digest"],
                   "The saved material or displacement fields changed after fitting.")
        stats = [(root/"input"/name).stat() for name in _IB_INPUTS]
        stamp = tuple((st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns) for st in stats)
        study, attrs, state = ib_view_data(root, j, status["result_digest"], entry["state_digest"],
                                          data["material_digest"], stamp)
        case = study.cases[j-1]
        return study.mesh, case, attrs, state, study, data
    cap = IBCapture(node)
    arrays, _ = cap.load_mesh()
    regions = [dict(name=r["name"], min=r["rmin"], max=r["rmax"]) for r in ib_form(node, "region")]
    layers = cap.materials(arrays)
    units = IBUnits({"thickness":node.evalParm("thickness"), **{
        k:node.evalParm(k+"_unit") for k in ("length","stress","force")}})
    m = IBMesh(arrays, regions, units.thickness)
    mats = IBMaterials(m, layers)
    attrs = {"region":mats.tags}
    for i, f in enumerate(mats.fiber_fields(mats.initial), 1):
        attrs["fiber"+str(i)] = f
    for i, (name, law, pair, raw) in enumerate(mats.layers, 1):
        for key in _IB_LAWS[law][1]:
            attrs.setdefault("material_"+key, np.zeros(len(m.c)))[mats.tags == i] = mats.initial[name+"."+key]
    cases = cap.cases()
    ib_require(0 < j <= len(cases), f"Select experiment 1 to {len(cases)} on Results.")
    return m, IBCase(cases[j-1],m,units), attrs, None, None, None


def ib_geometry(sop, saved):
    node, geo = sop.parent(), sop.geometry()
    try:
        m, case, attrs, state, study, data = ib_current(node, saved)
        y = m.x if state is None else m.x+state["u"]
        pts = geo.createPoints(np.ascontiguousarray(y, dtype=np.float64))
        if m.d == 3:
            for a,b,c,d in m.c:
                geo.createTetrahedronInPlace(pts[b],pts[c],pts[d],pts[a])
        else:
            geo.createPolygons(m.c[:,::-1].tolist())
        ib_float_attr(geo, "rest", m.x)
        ib_int_attr(geo, "Entity", m.body)
        ib_int_attr(geo, "material_region", attrs["region"])
        for k, raw in attrs.items():
            if k != "region":
                ib_float_attr(geo, k, raw, True)
        for part in case.parts:
            geo.createPointGroup("boundary_"+str(part["tag"])).add([pts[i] for i in part["nodes"]])
        if state is not None:
            ib_float_attr(geo, "solution", state["u"])
            ib_float_attr(geo, "reaction", state["reaction"])
            if case.probe:
                ib_float_attr(geo, "contact_force", state["contact_force"])
                ib_probe_attributes(geo, case, state)
            ib_float_attr(geo, "J", state["J"], True)
            ib_float_attr(geo, "deformation_gradient", state["F"], True)
            ib_float_attr(geo, "green_strain", ib_strain(state["F"],"green"), True)
            ib_detail(geo, "inverse_values", ib_json(data["values"]))
            ib_detail(geo, "inverse_length_unit", data["model_units"]["length"])
            ib_detail(geo, "inverse_force_unit", data["model_units"]["force"])
        ib_detail(geo, "inverse_case", case.name)
    except _IB_UI_ERRORS as exc:
        raise hou.NodeError(str(exc)) from exc


def ib_probe_attributes(geo, case, state):
    p = case.probe
    ib_detail(geo, "probe_axis", tuple(map(float, p.axis)))
    ib_detail(geo, "probe_radius", p.radius)
    if state is not None:
        ib_detail(geo, "probe_force", tuple(map(float, state["probe_force"])))
        ib_detail(geo, "probe_compression", float(state["probe_force"] @ p.axis))
        ib_detail(geo, "probe_depth", float(-state["probe_move"] @ p.axis - p.gap))


def ib_probe_geometry(sop):
    """Exact rigid surface for further use. Never merge these triangles into the tissue."""
    geo = sop.geometry()
    try:
        saved = bool(sop.parent().evalParm("view_results"))
        _, case, _, state, _, _ = ib_current(sop.parent(), saved)
        if not case.probe:
            return
        p = case.probe
        u = np.broadcast_to(state["probe_move"] if saved else np.zeros(3), p.points.shape)
        geo.createPoints(np.ascontiguousarray(p.points+u, dtype=np.float64))
        geo.createPolygons(p.faces[:, ::-1].tolist())
        ib_float_attr(geo, "rest", p.points)
        ib_float_attr(geo, "solution", u)
        if saved:
            ib_float_attr(geo, "contact_force", state["tool_force"])
        ib_detail(geo, "inverse_case", case.name)
        ib_detail(geo, "inverse_length_unit", case.units.labels["length"])
        ib_detail(geo, "inverse_force_unit", case.units.labels["force"])
        ib_probe_attributes(geo, case, state)
    except _IB_UI_ERRORS as exc:
        raise hou.NodeError(str(exc)) from exc


def ib_display_faces(m, node):
    if node.evalParm("cutaway"):
        ax = "xyz".index(node.evalParm("cut_axis"))
        ib_require(ax < m.d, "Choose a cut in the mesh plane.")
        cut = m.x[:,ax].min() + node.evalParm("cut_fraction")*m.span[ax]
        ids = np.flatnonzero(m.centers[:,ax] <= cut)
        ib_require(len(ids), "No cells in the section. Increase the depth.")
        if m.d == 2:
            return m.c[ids], ids
        raw = m.c[ids][:,np.array(_FACETS["tet"])].reshape(-1,3)
        _, first, counts = np.unique(ib_face_keys(raw), return_index=True, return_counts=True)
        first = first[counts == 1]
        return raw[first], ids[first//4]
    return (m.facets, m.owner) if m.d==3 else (m.c, np.arange(len(m.c)))


def ib_display_values(m, attrs, state, faces, owners, mode):
    if mode in ("displacement", "reaction", "contact"):
        if mode == "contact":
            ib_require("contact_force" in state, "Choose an indentation experiment to show nodal contact forces.")
        v = state[{"displacement":"u", "reaction":"reaction", "contact":"contact_force"}[mode]]
        return np.linalg.norm(v, axis=1)[faces].mean(axis=1)
    if mode == "regions":
        return attrs["region"][owners]
    if mode == "jacobian":
        return state["J"][owners]
    if mode in ("strain","hoop"):
        e = ib_strain(state["F"][owners],"green")
        if mode == "strain":
            return np.linalg.eigvalsh(e[:,:m.d,:m.d])[:,-1]
        r = m.x[faces].mean(axis=1)
        t = ib_unit(np.column_stack((-r[:,1],r[:,0],np.zeros(len(r)))), "circumferential direction")
        return np.einsum("ij,ijk,ik->i", t, e, t)
    if mode == "residual":
        return np.zeros(len(faces))
    ib_require("material_"+mode in attrs, "This material does not have that coefficient. Choose another field.")
    return attrs["material_"+mode][owners]


def ib_markers(study, case, state, amp, mode):
    coords, values, roles = [], [], []
    error = {}
    for i, value in zip(state["samples"], state["predicted"]):
        row = study.rows[i]
        if row["pos"] is None:
            continue
        for pos in (row["pos"], row["end"]):
            if pos is not None:
                key = tuple(pos)
                error.setdefault(key, []).append((abs(value-row["observed"])/row["sigma"],row["role"]))
    for pos, measures in error.items():
        k,b = study.located[pos][0]
        coords.append(np.asarray(pos)+amp*b@state["u"][study.mesh.c[k]])
        val, role = max(measures)
        values.append(val)
        roles.append(role)
    return np.array(coords), np.array(values), roles


def ib_view(sop):
    node, geo = sop.parent(), sop.geometry()
    try:
        saved = bool(node.evalParm("view_results"))
        m, case, attrs, st, study, data = ib_current(node, saved)
        mode = node.evalParm("color_mode")
        amp = node.evalParm("deformation") if saved else 0.
        y = m.x+amp*st["u"] if saved else m.x
        faces, owners = ib_display_faces(m,node)
        points = [y]
        polygons = [faces[:,::-1]]
        lines = []
        if saved:
            v = ib_display_values(m,attrs,st,faces,owners,mode)
            lo, hi = float(v.min()), float(v.max())
            colors = ib_palette(v,lo,hi)
            if mode == "residual":
                colors[:] = [.12,.17,.21]
        else:
            colors = np.tile([.19,.31,.36], (len(faces),1))
            side_colors = np.tile([.19,.31,.36], (len(m.facets),1))
            for part in case.parts:
                side_colors[part["ix"]] = {"fixed":[.04,.39,.94], "pressure":[.12,.73,.56],
                                           "displacement":[1.,.56,.10], "indentation":[.14,.55,.57]}.get(part["kind"],[1.,.31,.06])
            if m.d == 3:
                _, ix, j = np.intersect1d(ib_face_keys(faces), ib_face_keys(m.facets), return_indices=True)
                colors[ix] = side_colors[j]
            else:
                q = y[m.facets]+ib_unit(m.normals, "edge normal")[:,None,:]*m.span.max()*.018
                ids = len(y)+2*np.arange(len(q))
                polygons.append(np.c_[m.facets,ids+1,ids])
                points.append(q.reshape(-1,3))
                colors = np.vstack((colors,side_colors))
        line_colors = []
        if case.probe and node.evalParm("show_probe"):
            p = case.probe
            travel = amp*st["probe_move"] if saved else np.zeros(3)
            xyz = p.points+travel
            tris = p.faces
            if node.evalParm("cutaway"):
                ax = "xyz".index(node.evalParm("cut_axis"))
                cut = m.x[:, ax].min()+node.evalParm("cut_fraction")*m.span[ax]
                tris = tris[xyz[tris, ax].mean(axis=1) <= cut]
            if len(tris):
                # Use only visible vertices, so that framing a section frames its exposed edge.
                ids, remap = np.unique(tris, return_inverse=True)
                k = sum(len(arr) for arr in points)
                polygons.append(k+remap.reshape(-1,3)[:,::-1])
                points.append(xyz[ids])
                tint = np.tile([.40,.55,.67], (len(tris),1))
                if saved:
                    force = np.linalg.norm(st["tool_force"], axis=1)
                    tint[force[tris].max(axis=1) > 0.] = [1.,.47,.09]
                colors = np.vstack((colors, tint))
            center = p.center+travel
            a = center+p.radius*p.axis
            tangent = ib_unit(np.cross(np.eye(3)[np.argmin(abs(p.axis))], p.axis), "probe tangent")
            b = a+.11*p.radius*p.axis
            arrow = np.array([b+.46*p.radius*p.axis, b, b+.13*p.radius*(p.axis+tangent),
                              b+.13*p.radius*(p.axis-tangent)])
            k = sum(len(arr) for arr in points)
            points.append(arrow)
            lines.append(k+np.array([[0,1],[1,2],[1,3]]))
            line_colors.append(np.tile([1.,.59,.16],(3,1)))
        if node.evalParm("show_fibers") and "fiber1" in attrs:
            ii = np.arange(0,len(owners), max(1, math.ceil(len(owners)/4000)))
            corners = y[faces[ii]]
            normal = ib_unit(np.cross(corners[:,1]-corners[:,0],corners[:,2]-corners[:,0]), "surface normal")
            a = corners.mean(axis=1)+m.span.max()*.001*normal
            half = np.linalg.norm(corners[:,1]-corners[:,0],axis=1)*.25
            for key,col in (("fiber1",[1.,.95,.74]),("fiber2",[.12,.055,.14])):
                if key not in attrs:
                    continue
                v = attrs[key][owners[ii]]
                if saved:
                    v = (1-amp)*v+amp*np.einsum("ijk,ik->ij",st["F"][owners[ii]],v)
                d = ib_unit(v,"fiber direction")*half[:,None]*node.evalParm("glyph_scale")
                k = sum(len(arr) for arr in points)
                lines.append(k+np.arange(2*len(v)).reshape(-1,2))
                points.append(np.stack((a-d,a+d),axis=1).reshape(-1,3))
                line_colors.append(np.tile(col,(len(v),1)))
        if saved and (node.evalParm("show_samples") or mode == "residual"):
            p, err, roles = ib_markers(study,case,st,amp,mode)
            if len(p):
                if mode == "residual":
                    lo, hi = 0., max(float(err.max()),1.)
                    tint = ib_palette(err,lo,hi)
                else:
                    tint = np.array([[1.,.48,.12] if role=="check" else [.77,1.,.94] for role in roles])
                size = m.span.max()*.009*node.evalParm("glyph_scale")
                ico = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])
                triangles = np.array([[0,4,2],[2,4,1],[1,4,3],[3,4,0],[0,2,5],[2,1,5],[1,3,5],[3,0,5]])
                k = sum(len(arr) for arr in points)
                points.append((p[:,None,:]+size*ico).reshape(-1,3))
                polygons.append((k+6*np.arange(len(p))[:,None,None]+triangles).reshape(-1,3))
                colors = np.vstack((colors,np.repeat(tint,8,axis=0)))
            elif mode == "residual":
                raise IBInputError("This case has no spatial measurements. Inspect regional errors in the report.")
        geo.createPoints(np.ascontiguousarray(np.vstack(points),dtype=np.float64))
        for polys in polygons:
            geo.createPolygons(polys.tolist())
        for paths in lines:
            geo.createPolygons(paths.tolist(),False)
        ib_float_attr(geo,"Cd",np.vstack([colors]+line_colors),True)
        if saved:
            ib_detail(geo,"range_min",lo)
            ib_detail(geo,"range_max",hi)
        ib_detail(geo,"case_name",case.name)
    except _IB_UI_ERRORS as exc:
        raise hou.NodeError(str(exc)) from exc


def ib_view_info(kwargs):
    node = kwargs["node"]
    try:
        if node.evalParm("view_results"):
            root, data, _ = ib_finished(node, check=False)
            result, _ = ib_case_result(node, root, data)
            text = (f"{result['name']}   ·   {result['role']}   ·   J from "
                    f"{result['min_J']:.5g} to {result['max_J']:.5g}\n"
                    "Use output for the specimen and MEASUREMENTS for the readings.")
            if "probe" in result:
                p, units = result["probe"], data["model_units"]
                text = (f"{result['name']}   ·   {result['role']}   ·   {p['depth']:.5g} {units['length']} indentation\n"
                        f"Force {p['compression']:.5g} {units['force']}   ·   Gap {p['gap']:.4g} {units['length']}   ·   "
                        f"Minimum J {result['min_J']:.4g}")
        else:
            text = "Setup shows reference positions and boundary assignments."
    except _IB_UI_ERRORS as exc:
        text = str(exc)
    with hou.undos.disabler():
        node.parm("view_summary").set(text)


def ib_sample_geometry(sop):
    """One point per scalar measurement, independent of the viewport deformation multiplier."""
    geo = sop.geometry()
    try:
        mesh, case, attrs, state, study, data = ib_current(sop.parent(), True)
        ids, pred = state["samples"], state["predicted"]
        ib_detail(geo, "inverse_case", case.name)
        ib_detail(geo, "inverse_length_unit", data["model_units"]["length"])
        if not len(ids):
            return
        rows = [study.rows[i] for i in ids]
        centers = {}
        for role, indices, op in study.operators[case.name]:
            if op.point:
                continue
            if op.kind == "probe_force":
                rest_tip = case.probe.center-case.probe.radius*case.probe.axis
                centers[(op.kind, op.rows[0]["region"], op.rows[0]["scope"])] = (rest_tip, state["probe_move"])
                continue
            if op.kind == "pressure":
                ix = case.parts[0]["ix"]
                nodes, weights = mesh.facets[ix], mesh.area[ix]/mesh.area[ix].sum()
            else:
                nodes, weights = op.nodes, op.weights
            centers[(op.kind, op.rows[0]["region"], op.rows[0]["scope"])] = (
                weights @ mesh.x[nodes].mean(axis=1), weights @ state["u"][nodes].mean(axis=1))
        xyz, rest, end = [], [], []
        for row in rows:
            if row["pos"] is not None:
                x = row["pos"]
                k, b = study.located[tuple(x)][0]
                u = b@state["u"][mesh.c[k]]
            else:
                x, u = centers[row["kind"], row["region"], row["scope"]]
            xyz.append(x+u)
            rest.append(x)
            end.append(x if row["end"] is None else row["end"])
        geo.createPoints(np.ascontiguousarray(xyz, dtype=np.float64))
        err = pred-study.y[ids]
        z = err/study.sd[ids]
        for name, values in (("rest",rest), ("rest_end",end), ("observed",study.y[ids]), ("predicted",pred),
                             ("sigma",study.sd[ids]), ("effective_weight",study.weights[ids]),
                             ("rho",[q["rho"] for q in rows]), ("error",err), ("standardized_error",z), ("Cd",ib_palette(abs(z),0.,3.))):
            ib_float_attr(geo,name,values)
        for name in ("channel","sample","kind","component","scope","region","role","frame","unit","shear","group"):
            geo.addAttrib(hou.attribType.Point, name, "")
            geo.setPointStringAttribValues(name,[str(q[name]) for q in rows])
        geo.addAttrib(hou.attribType.Point, "row_number", 0)
        geo.setPointIntAttribValues("row_number", (ids+1).tolist())
    except _IB_UI_ERRORS as exc:
        raise hou.NodeError(str(exc)) from exc


def ib_extract(kwargs):
    node = kwargs["node"]
    try:
        ib_finished(node)
        sop = node.node("MEASUREMENTS")
        sop.cook(force=True)
        ib_require(not sop.errors(), " ".join(sop.errors()))
        ib_require(sop.geometry().intrinsicValue("pointcount"), "This case has no observations.")
        with hou.undos.group("Extract inverse measurements"):
            obj = node.parent().createNode("geo", node.name()+"_measurements")
            obj.setPosition(node.position()+hou.Vector2(3., -1.5))
            merge = obj.createNode("object_merge","measured_and_predicted")
            merge.parm("objpath1").set(merge.relativePathTo(sop))
            merge.parm("xformtype").set(1)
            merge.setDisplayFlag(True)
            obj.setDisplayFlag(True)
            obj.setCurrent(True, clear_all_selected=True)
        return merge
    except _IB_UI_ERRORS as exc:
        return ib_error(node, exc)
