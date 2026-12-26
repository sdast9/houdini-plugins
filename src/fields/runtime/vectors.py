"""Optional viewport guides. Keep the output and FIELD_RESULTS SOPs free of glyphs."""


def _arrow_field(geo):
    # If the selected field is a vector, visualize that vector. Otherwise
    # pair scalar coloring with the most useful vector for this simulation.
    name = geo.attribValue("field_name")
    if geo.findPointAttrib(name).size() == 3:
        return name
    mode = geo.attribValue("simulation")
    if mode in _FLOW:
        return "velocity"
    return {"thermo": "displacement", "electric": "electric_field"}.get(mode, "solution_gradient")


def _triples(geo, name):
    return np.frombuffer(geo.pointFloatAttribValuesAsString(name), np.float32).reshape(-1, 3)


def cook_vectors(sop):
    geo, node = sop.geometry(), sop.parent()
    name = _arrow_field(geo)
    field = geo.findPointAttrib(name)
    if field is None or field.size() != 3:
        raise hou.NodeWarning("No vectors here. Enable Export Gradients before running a scalar case.")
    positions = _triples(geo, "P").astype(np.float64)
    vectors = _triples(geo, name).astype(np.float64)
    span = float(np.ptp(positions, axis=0).max())
    magnitude = np.linalg.norm(vectors, axis=1)
    peak = float(magnitude.max())
    length = node.evalParm("arrow_length")
    if not (math.isfinite(length) and length > 0):
        raise hou.NodeWarning("Use a positive Arrow Length.")
    if not peak or not span:
        raise hou.NodeWarning(f"{name} is zero on the displayed surface.")
    # Duplicated element points stay untouched. Draw one representative
    # sample in each occupied bin, skipping near-zero vectors.
    valid = np.flatnonzero(magnitude >= peak*1e-4)
    bins = np.rint((positions[valid]-positions.min(axis=0)) * (node.evalParm("arrow_density") / span))
    take = valid[np.unique(bins, axis=0, return_index=True)[1]]
    a = positions[take]
    planar = geo.attribValue("field_dimension") == 2
    if planar:
        a[:, 2] += span * .0005
    d = vectors[take] * (span * length / peak)
    b = a + d
    cross = np.cross(d, [0., 0., 1.])
    axial = np.linalg.norm(cross, axis=1) < np.linalg.norm(d, axis=1) * .1
    cross[axial] = np.cross(d[axial], [0., 1., 0.])
    cross *= (np.linalg.norm(d, axis=1)/np.linalg.norm(cross, axis=1))[:, None]
    offsets = [cross]
    if not planar:
        offsets.append(np.cross(vectors[take] / magnitude[take, None], cross))
    tail = b - .27*d
    xyz = [a, b]
    lines = [[0, 1]]
    for offset in offsets:
        lines.extend([[len(xyz), 1], [len(xyz)+1, 1]])
        xyz.extend([tail + .14*offset, tail - .14*offset])
    cd = _triples(geo, "Cd")
    bright = (cd[take] @ [.21, .72, .07]) > .33
    ink = np.where(bright[:, None], [0.008, .013, .036], [1., 1., 1.])
    count = len(a)
    geo.createPoints(np.ascontiguousarray(np.concatenate(xyz)))
    ids = len(positions) + np.arange(count)[:, None, None] + count*np.array(lines)
    strokes = geo.createPolygons(ids.reshape(-1, 2).tolist(), False)
    geo.createPrimGroup("vector_guides").add(strokes)
    geo.setPointFloatAttribValuesFromString("Cd", np.vstack([cd]+[ink]*len(xyz)).astype(np.float32).tobytes())
    _detail(geo, "arrow_field", name)
    _detail(geo, "arrow_count", count)
    _detail(geo, "arrow_max", peak)
