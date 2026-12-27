def _unassigned_side(values):
    # GeometryLoader.cpp returns INT_MAX when no boundary selection matched.
    # In a Houdini float32 attribute that rounds to 2**31.
    return (values == 2147483647) | (values == 2147483648)


def _scan_reduced(node, mesh, field, reduction):
    """Per-point displayed scalar for one mesh -- mirrors the color VEX."""
    raw = _mesh_field(mesh, field)
    if raw is None:
        return None
    reduced = np.asarray(_reduce_array(raw, reduction), dtype=np.float64)
    if field == "sidesets":
        return np.where(_unassigned_side(reduced), np.nan, reduced)
    return reduced


_REFERENCE_CACHE = OrderedDict()
_REFERENCE_CACHE_MAX_BYTES = 128 << 20
_REFERENCE_CACHE_SIZE = 8


def _reference_reduced(node, path, block, field, reduction):
    """Reference topology and reduced field, or (None, None)."""
    if not node.evalParm("reference_enable") or _linked(node):
        return None, None
    step = frame_step(node, node.evalParm("reference_frame"))
    pvd_key = (_file_key(path), _frame_signature(path, step))
    prefix = (pvd_key, step, block, field, reduction)
    # Look up the last topology for this exact on-disk frame identity before
    # loading a mesh. A VTU larger than the parser's LRU could evict it.
    cached = next((key for key in reversed(_REFERENCE_CACHE)
                   if key[:-1] == prefix), None)
    if cached is not None:
        _REFERENCE_CACHE.move_to_end(cached)
        return cached[-1], _REFERENCE_CACHE[cached]
    mesh = load_block(path, step, block, fallback=False)
    if mesh is None:
        return None, None
    topology = mesh["topo_key"]
    values = _scan_reduced(node, mesh, field, reduction)
    if values is not None and values.nbytes <= _REFERENCE_CACHE_MAX_BYTES:
        # Own the reduced array so a scalar view cannot pin a full field.
        _REFERENCE_CACHE[(*prefix, topology)] = values.copy()
        while (len(_REFERENCE_CACHE) > _REFERENCE_CACHE_SIZE
               or sum(v.nbytes for v in _REFERENCE_CACHE.values())
               > _REFERENCE_CACHE_MAX_BYTES):
            _REFERENCE_CACHE.popitem(last=False)
    return topology, values


def _percent_delta(values, reference):
    finite = np.isfinite(values) & np.isfinite(reference)
    scale = max(np.max(np.abs(values), where=np.isfinite(values), initial=0.0),
                np.max(np.abs(reference), where=np.isfinite(reference), initial=0.0))
    tol = 1e-12 * scale
    delta = values - reference
    baseline = np.abs(reference)
    near_zero = np.isfinite(reference) & (baseline <= tol)
    percent = np.full(len(values), np.nan)
    percent[finite & near_zero & (np.abs(delta) <= tol)] = 0.0
    np.divide(delta, baseline, out=percent, where=finite & ~near_zero)
    percent *= 100.0
    return percent, int(np.count_nonzero(near_zero))


def _apply_reference(values, reference_reduced, mode):
    """Apply the reference comparison the color VEX would (difference/abs/%)."""
    if reference_reduced is None or len(reference_reduced) != len(values):
        return values
    if mode == "percent":
        return _percent_delta(values, reference_reduced)[0]
    delta = values - reference_reduced
    return np.abs(delta) if mode == "absolute" else delta


def _coincidence_groups(points, body=None):
    """Return (group id per point, representative flag) for coincident nodes.

    PolyFEM writes per-element duplicated vertices; `inverse` labels which
    physical vertex each point is, and `representative` is 1 for exactly one
    point per physical vertex (used to draw a single glyph per node). With
    PolyFEM body ids, points of different bodies are never one vertex: two
    bodies touching (or sharing an interface) keep their own values when the
    display averages over a vertex.
    """
    keys = np.round(np.asarray(points, dtype=np.float64), 9)
    columns = list(keys.T)
    if body is not None and len(keys) and len(body) == len(keys):
        columns.append(np.rint(np.asarray(
            body, dtype=np.float64).reshape(len(keys), -1)[:, 0]))
    # Stable sort preserves both np.unique(axis=0)'s lexicographic ids and
    # the first input point as the representative. Avoid the structured
    # record comparisons and full sorted matrix on discontinuous meshes.
    order = np.lexsort(columns[::-1])
    first = np.zeros(len(points), dtype=bool)
    first[:1] = True
    for column in columns:
        ordered = column[order]
        first[1:] |= ordered[1:] != ordered[:-1]
    inverse = np.empty(len(points), dtype=np.int64)
    inverse[order] = np.cumsum(first) - 1
    representative = np.empty(len(points), dtype=np.float64)
    representative[order] = first
    return inverse, representative


# Element faces in the order the boundary_display wrangle emits them: the
# build_prims vertex order of each volume prim, indexed by Houdini's
# tet_faceindex / hex_faceindex tables.
_FACE_TABLES = {
    "tet": (np.array([1, 2, 3, 0]),
            np.array([[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]])),
    "hex": (np.array([0, 1, 3, 2, 4, 5, 7, 6]),
            np.array([[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4],
                      [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]])),
}


def _interior_face_bits(conn, family, inverse, body=None):
    """Per cell, bit f set when face f is shared with another cell.

    PolyFEM gives every element its own copy of its vertices, so faces are
    matched through the coincidence groups (and the body id, so an interface
    between two bodies stays visible when one of them is hidden).
    """
    prim_order, face_index = _FACE_TABLES[family]
    conn = np.asarray(conn, dtype=np.int64)
    if not len(conn):
        return np.zeros(0, dtype=np.int64)
    faces = conn[:, prim_order[face_index]]            # (cells, faces, k)
    cells, n_faces, _ = faces.shape
    keys = inverse[faces].reshape(cells * n_faces, -1)
    keys.sort(axis=1)
    face_body = None
    if body is not None and len(body) == len(inverse):
        body = np.rint(np.asarray(body, dtype=np.float64).ravel())
        face_body = body[faces[:, :, 0].ravel()]
    # Lossless integer packing only when all vertex ids fit, and only
    # within one body. Larger meshes and interfaces retain the full key.
    bits = int(np.max(inverse)).bit_length()
    if (bits * keys.shape[1] <= 63
            and (face_body is None or np.all(face_body == face_body[0]))):
        packed = keys[:, 0].astype(np.int64, copy=True)
        for column in keys.T[1:]:
            packed <<= bits
            packed |= column
        order = np.argsort(packed)
        ordered = packed[order]
        same = ordered[1:] == ordered[:-1]
    else:
        if face_body is not None:
            keys = np.column_stack((keys, face_body))
        order = np.lexsort(keys.T[::-1])
        ordered = keys[order]
        same = np.all(ordered[1:] == ordered[:-1], axis=1)
    shared = np.zeros(len(keys), dtype=bool)
    shared[1:] |= same
    shared[:-1] |= same
    interior = np.empty(len(keys), dtype=bool)
    interior[order] = shared
    weights = np.left_shift(1, np.arange(n_faces, dtype=np.int64))
    return (interior.reshape(cells, n_faces) * weights).sum(axis=1)


def _coincidence_inverse(points, body=None):
    """Group id per point for coincident (duplicated) mesh vertices."""
    return _coincidence_groups(points, body)[0]


def _nodal_average(values, inverse):
    """Average `values` over coincidence groups (FEM nodal recovery)."""
    finite = np.isfinite(values)
    size = int(inverse.max()) + 1 if len(inverse) else 0
    sums = np.bincount(inverse[finite], weights=values[finite], minlength=size)
    counts = np.bincount(inverse[finite], minlength=size)
    averaged = np.divide(sums, counts, out=np.full(size, np.nan, np.float64),
                         where=counts > 0)
    return averaged[inverse]


# Memoized results of the last all-frames scan (Auto Range: All Frames), so a
# repeat is instant. Keyed on everything that changes the per-frame
# value; a settings or file change invalidates it. Bounded so a huge sequence
# is recomputed rather than pinned in RAM.
_SCAN_CACHE = {}
_EXTREMA_CACHE = {}
_SCAN_CACHE_MAX_BYTES = 64 << 20
_SCAN_CACHE_MAX_SINGLE_ROW_BYTES = 96 << 20
_SCAN_CACHE_MAX_ROWS = 32768
_RANGE_SAMPLE_MAX_VALUES = (128 << 20) // np.dtype(np.float64).itemsize
_RANGE_CHUNK_VALUES = 65536


def _scan_key(node, path):
    try:
        file_key = _file_key(path)
    except Exception:
        file_key = path
    return (file_key, node.evalParm("data_epoch"), node.evalParm("color_attrib"),
            _menu_token(node, "color_reduction"),
            bool(node.evalParm("smooth_field")), _source_block_token(node),
            bool(node.evalParm("reference_enable")),
            frame_step(node, node.evalParm("reference_frame")),
            _menu_token(node, "reference_mode"), _comparison_source_key(node, path),
            node.evalParm("visible_bodies").strip())


def _range_inputs(path, count, progress, start):
    """Fixed-size identity of the PVD, VTM pointers and result files."""
    digest = hashlib.blake2b(digest_size=16)
    digest.update(os.fsencode(repr(_file_key(path))))
    for step in range(count):
        if step % 128 == 0:
            progress.updateLongProgress(start + .05 * step / count,
                                        "Checking result files")
        digest.update(os.fsencode(repr(_frame_signature(path, step))))
    return digest.digest()


def _scan_displayed_values(node, path, cache_rows=True):
    """Yield (frame, timestep, values) of the displayed scalar for every frame,
    reusing the cached result when the scan settings and PVD file are
    unchanged. See _scan_frames for the (uncached) computation."""
    key = _scan_key(node, path)
    if _SCAN_CACHE.get("key") == key:
        for row in _SCAN_CACHE["rows"]:
            yield row
        return
    _SCAN_CACHE.clear()
    rows = [] if cache_rows else None
    total = 0
    for frame, timestep, values in _scan_frames(node, path):
        if rows is not None:
            size = 0 if values is None else values.size * np.dtype(np.float64).itemsize
            total += size
            # Cache a single dense frame under its own hard cap. Sequences
            # with multiple rows use the smaller aggregate budget so they
            # leave more room for the live input frame.
            if (size > _SCAN_CACHE_MAX_SINGLE_ROW_BYTES
                    or (rows and total > _SCAN_CACHE_MAX_BYTES)
                    or len(rows) >= _SCAN_CACHE_MAX_ROWS):
                rows = None
            else:
                rows.append((frame, timestep,
                             None if values is None else values.astype(np.float64)))
        yield frame, timestep, values
    if rows is not None:
        _SCAN_CACHE["key"] = key
        _SCAN_CACHE["rows"] = rows
    else:
        _SCAN_CACHE.clear()


def _scan_frames(node, path, frames=None):
    """Compute (frame, timestep, values) per frame -- pure numpy, an exact
    mirror of the color stage (reduction, reference comparison, smoothing
    `_avg` preference, nodal averaging, body visibility). No network cook and
    no frame change, so the range agrees with the viewport. `frames` limits
    the scan to some frame numbers (default: every frame).
    """
    entries = read_pvd(path)
    field = node.evalParm("color_attrib")
    reduction = _menu_token(node, "color_reduction")
    block = _source_block_token(node)
    comparing = bool(node.evalParm("reference_enable"))
    linked = comparing and _linked(node)
    first = _readback_first(path)
    try:
        reference_topo, reference_reduced = _reference_reduced(
            node, path, block, field, reduction)
    except (OSError, ET.ParseError, VtuParseError, ValueError):
        reference_topo, reference_reduced = None, None
    reference_mode = _menu_token(node, "reference_mode")
    smooth = field != "sidesets" and bool(node.evalParm("smooth_field"))
    visible = _visible_body_set(node)
    inverse = None
    geometry_key = None
    for frame in (range(len(entries)) if frames is None else frames):
        timestep = entries[frame][0]
        if frame < first:
            yield frame, timestep, None
            continue
        try:
            mesh = load_block(path, frame, block, fallback=False)
        except Exception:
            yield frame, timestep, None
            continue
        if mesh is None:
            yield frame, timestep, None
            continue
        matched = (comparing and reference_reduced is not None
                   and mesh["topo_key"] == reference_topo
                   and len(mesh["points"]) == len(reference_reduced))
        if linked:
            try:
                a, b, _, _, _, _ = _linked_values(node, path, frame, block, mesh, field, reduction)
                values = _apply_reference(a, b, reference_mode)
            except (OSError, ET.ParseError, VtuParseError, ValueError, KeyError,
                    IndexError, TypeError, OverflowError):
                yield frame, timestep, None
                continue
        elif comparing and not matched and frames is None:
            yield frame, timestep, None
            continue
        elif matched:
            values = _scan_reduced(node, mesh, field, reduction)
            if values is not None:
                values = _apply_reference(
                    values, reference_reduced, reference_mode)
        else:
            # smoothing prefers PolyFEM's continuous _avg field where present
            effective = field
            if smooth:
                candidate = field + "_avg"
                names = {_field_name(name) for name in mesh["point_data"]}
                if candidate in names:
                    effective = candidate
            values = _scan_reduced(node, mesh, effective, reduction)
        if values is not None and smooth:
            key = _rest_geometry_digest(mesh)
            if key != geometry_key:
                inverse = _coincidence_inverse(
                    mesh["points"], mesh["point_data"].get("body_ids"))
                geometry_key = key
            values = _nodal_average(values, inverse)
        # Restrict the range to the bodies that are displayed.
        if values is not None and visible is not None:
            body = mesh["point_data"].get("body_ids")
            if body is not None:
                shown = np.isin(np.rint(np.asarray(body).ravel()), list(visible))
                values = np.where(shown, values, np.nan)
        yield frame, timestep, values


def _build_block_geometry(mesh, block_name, slug, colors, values, components):
    """Build one supplementary block in a standalone geometry (bulk attrs)."""
    block = hou.Geometry()
    positions = np.ascontiguousarray(mesh["points"], dtype=np.float64)
    _create_mesh_points(block, positions)
    n = len(positions)

    block.addAttrib(hou.attribType.Point, "Cd", (1.0, 1.0, 1.0),
                    create_local_variable=False)
    _set_floats(block.setPointFloatAttribValuesFromString, "Cd", colors)
    block.addAttrib(hou.attribType.Point, "pvd_block", "")
    block.setPointStringAttribValues("pvd_block", (block_name,) * n)

    if values is not None:
        name = f"readpvd_{slug}_{mesh['_field_name']}"
        if components == 1:
            block.addAttrib(hou.attribType.Point, name, 0.0,
                            create_local_variable=False)
            arr = np.asarray(values, dtype=np.float64)
        else:
            width = 3 if components in (2, 3) else components
            block.addAttrib(hou.attribType.Point, name,
                            tuple(0.0 for _ in range(width)),
                            create_local_variable=False)
            arr = np.zeros((n, width), dtype=np.float64)
            arr[:, :components] = np.asarray(values, dtype=np.float64
                                             ).reshape(n, components)
        _set_floats(block.setPointFloatAttribValuesFromString, name, arr)

    points = block.points()
    prim_group = block.createPrimGroup(f"readpvd_block_{slug}")
    point_group = block.createPointGroup(f"readpvd_block_{slug}")
    point_group.add(points)
    for family, connectivity in mesh["cells"].items():
        # VTK corners into Houdini's vertex order, as build_prims does
        # (_FACE_TABLES): positive tets, untwisted hexes
        if family == "tet":
            for indices in connectivity:
                prim_group.add(block.createTetrahedronInPlace(
                    *(points[int(indices[k])] for k in (1, 2, 3, 0))))
        elif family == "hex":
            for indices in connectivity:
                prim_group.add(block.createHexahedronInPlace(
                    *(points[int(indices[k])]
                      for k in (0, 1, 3, 2, 4, 5, 7, 6))))
        elif family == "line":
            for indices in connectivity:
                prim = block.createPolygon(is_closed=False)
                for i in indices:
                    prim.addVertex(points[int(i)])
                prim_group.add(prim)
        elif family == "point":
            continue  # points already exist; 1-vertex polygons are invalid
        else:  # tri / quad: bulk creation (>=3 verts)
            for prim in block.createPolygons(
                    tuple(tuple(int(i) for i in indices)
                          for indices in connectivity)):
                prim_group.add(prim)
    block.addAttrib(hou.attribType.Prim, "pvd_block", "")
    block.setPrimStringAttribValues(
        "pvd_block", (block_name,) * len(block.prims()))
    return block


def _sample_ramp_vectorized(ramp, normalized, finite, invalid_rgb,
                            lut_size=513):
    """Evaluate a Houdini color ramp over a NumPy array via a uniform LUT.

    Avoids calling ramp.lookup() in a Python loop per vertex.
    """
    n = len(normalized)
    if n == 0:
        return np.empty((0, 3), dtype=np.float64)
    lut = np.asarray(
        [ramp.lookup(i / (lut_size - 1)) for i in range(lut_size)],
        dtype=np.float64)
    scaled = np.where(finite, np.clip(normalized, 0.0, 1.0), 0.0) * (lut_size - 1)
    idx0 = np.floor(scaled).astype(np.intp)
    idx1 = np.minimum(idx0 + 1, lut_size - 1)
    frac = (scaled - idx0)[:, None]
    colors = lut[idx0] * (1.0 - frac) + lut[idx1] * frac
    if not np.all(finite):
        colors[~finite] = invalid_rgb
    return colors


_OVERLAY_SYMBOLS = {"Volume": "tetrahedra", "Surface": "dots",
                    "Contact": "diamonds", "Points": "boxes"}
_OVERLAY_SAMPLE_CACHE = OrderedDict()


def _requested_overlays(asset):
    if not asset.evalParm("show_multi_blocks"):
        return []
    primary = _source_block_token(asset)
    return [name for name in _OVERLAY_SYMBOLS
            if name != primary and asset.evalParm(f"multi_{name.lower()}_show")]


def _overlay_mask(asset, mesh, positions, field):
    """Cull by the sample center. Never cut, fill or interpolate a marker."""
    mask = None
    visible = _visible_body_set(asset)
    if visible is None and asset.evalParm("visible_bodies").strip():
        raise ValueError("check the body IDs in Visible Bodies")
    if visible is not None:
        body = mesh["point_data"].get("body_ids")
        if body is None or np.size(body) != len(positions):
            raise ValueError("no body IDs for Visible Bodies")
        mask = np.isin(np.rint(np.asarray(body).ravel()), list(visible))
    if field == "sidesets":
        ids = _mesh_point_field(mesh, field)
        if ids is None or ids.size != len(positions):
            raise ValueError("missing field sidesets")
        assigned = ~_unassigned_side(ids.ravel())
        mask = assigned if mask is None else mask & assigned
    mode = asset.evalParm("clip_mode")
    if mode:
        normal = np.asarray(asset.evalParmTuple("clip_direction"))
        length = np.linalg.norm(normal)
        if not length:
            raise ValueError("set a nonzero Clip Direction")
        normal = normal / length
        origin = asset.evalParmTuple("clip_origin")
        distance = positions @ normal - np.dot(origin, normal)
        if mode == 2:
            keep = np.abs(distance) <= 0.5 * asset.evalParm("slice_thickness")
        else:
            above = _menu_token(asset, "clip_keep") == "above"
            keep = distance >= 0 if above else distance <= 0
        mask = keep if mask is None else mask & keep
    return mask


def _overlay_positions(mesh, deformed):
    positions = np.asarray(mesh["points"], dtype=np.float64)
    at_rest = bool(deformed)
    if deformed:
        for key in ("solution", "displacement"):
            array = mesh["point_data"].get(key)
            if array is not None and array.ndim == 2 and array.shape[1] in (2, 3):
                positions = positions + _point_vectors(mesh, key)
                at_rest = False
                break
    if not np.isfinite(positions).all():
        raise ValueError("nonfinite display coordinates")
    _check_display_points({"points": positions})
    return positions, at_rest


def _balanced_rows(mesh, rows, count, limit):
    """Give small bodies a fair share before spending the remaining budget."""
    uniform = np.linspace(0, count - 1, limit, dtype=np.intp)
    body = mesh["point_data"].get("body_ids")
    if body is None or np.size(body) != len(mesh["points"]):
        return uniform
    ids = np.asarray(body).ravel()
    if rows is not None:
        ids = ids[rows]
    if not np.isfinite(ids).all() or ids.min() == ids.max():
        return uniform

    # Points usually arrive grouped by body. Only sort interleaved data,
    # retaining file order within each ID so scrubbing is deterministic.
    ids = np.rint(ids)
    order = None
    if (ids[1:] < ids[:-1]).any():
        order = np.argsort(ids, kind="stable")
        ids = ids[order]
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    sizes = np.diff(np.r_[starts, count])
    if len(sizes) >= limit:
        selected = starts[np.linspace(0, len(starts) - 1, limit, dtype=np.intp)]
    else:
        remaining = limit
        chunks = []
        for i, group in enumerate(np.argsort(sizes, kind="stable")):
            take = min(sizes[group], remaining // (len(sizes) - i))
            start = starts[group]
            chunks.append(np.linspace(start, start + sizes[group] - 1, take,
                                      dtype=np.intp))
            remaining -= take
        selected = np.concatenate(chunks)
    return np.sort(selected if order is None else order[selected])


def _overlay_rows(asset, mesh, positions, limit, field):
    mask = _overlay_mask(asset, mesh, positions, field)

    rows = np.flatnonzero(mask) if mask is not None else None
    count = len(positions) if rows is None else len(rows)
    if 0 < limit < count:
        sample = _balanced_rows(mesh, rows, count, limit)
        rows = sample if rows is None else rows[sample]
    elif rows is None:
        rows = np.arange(count)
    # Per-element copies of a vertex can carry different discontinuous
    # values. Keep the first sampled row at each displayed position, never
    # average body IDs, side sets or stresses. Preserve original row order.
    _, first = np.unique(positions[rows].astype(np.float32), axis=0,
                         return_index=True)
    return rows[np.sort(first)], count


def _overlay_cache_key(asset, path, key, field):
    limit = int(asset.evalParm("multi_marker_limit"))
    if (0 < limit <= 4096 and asset.evalParm("cache")
            and not asset.evalParm("clip_mode")
            and not asset.evalParm("visible_bodies").strip()):
        return (os.path.abspath(path), key, field, asset.evalParm("show_deformed"), limit)
    return None


def _overlay_data(asset, path, file, field):
    """Cache only compact, uncolored samples, never views into full meshes.

    48 x 4096 x (3 coordinates + 9 components + 1 row ID) x 8 bytes
    bounds array storage below 20 MiB across readers. Filtered previews
    use the full mesh directly to avoid reusing the wrong section.
    """
    limit = int(asset.evalParm("multi_marker_limit"))
    deformed = asset.evalParm("show_deformed")
    key = _overlay_cache_key(asset, path, _file_key(file), field)
    if key in _OVERLAY_SAMPLE_CACHE:
        _OVERLAY_SAMPLE_CACHE.move_to_end(key)
        return _OVERLAY_SAMPLE_CACHE[key]
    mesh = read_mesh_cached(file)
    positions, at_rest = _overlay_positions(mesh, deformed)
    rows, count = _overlay_rows(asset, mesh, positions, limit, field)
    values = None
    if field:
        values = _mesh_point_field(mesh, field)
        if values is None:
            raise ValueError(f"missing field {_display_name(field)}")
        values = values[rows]
        if values.ndim != 1 and (values.ndim != 2 or values.shape[1] not in (1, 2, 3, 9)):
            raise ValueError("unsupported field shape")
    data = positions[rows], rows, count, values, at_rest, len(positions)
    if key is not None:
        _OVERLAY_SAMPLE_CACHE[key] = data
        if len(_OVERLAY_SAMPLE_CACHE) > 48:
            _OVERLAY_SAMPLE_CACHE.popitem(last=False)
    return data


def fit_overlay_range(kwargs):
    """Fit all eligible rows, including unsampled extrema and duplicates."""
    asset = kwargs["node"]
    slug = kwargs["parm"].name().removeprefix("multi_").removesuffix("_fit")
    target = asset.parmTuple(f"multi_{slug}_range")
    if any(p.keyframes() or p.isLocked() or p.getReferencedParm() != p
           for p in target):
        _message("This range is locked, animated or linked. Its values have been kept.")
        return
    try:
        mesh = load_block(asset.evalParm("PVD_file"), entry_index(asset),
                          slug.title(), fallback=False)
        if mesh is None:
            raise ValueError("block unavailable at this step")
        field = asset.evalParm(f"multi_{slug}_field").strip()
        values = _mesh_point_field(mesh, field) if field else None
        if values is None:
            raise ValueError("choose an available field")
        positions, _ = _overlay_positions(mesh, asset.evalParm("show_deformed"))
        mask = _overlay_mask(asset, mesh, positions, field)
        reduced = _reduce_array(values, _menu_token(asset, f"multi_{slug}_reduction"))
        finite = np.isfinite(reduced)
        if mask is not None:
            finite &= mask
        if not finite.any():
            raise ValueError("no finite values in the selected bodies and section")
        lo = float(reduced.min(where=finite, initial=np.inf))
        hi = float(reduced.max(where=finite, initial=-np.inf))
        if lo == hi:
            lo, hi = (0., 1.) if lo == 0. else (min(lo, 0.), max(hi, 0.))
        target.set((lo, hi))
    except (OSError, ET.ParseError, VtuParseError, ValueError, OverflowError,
            hou.OperationFailed) as exc:
        _message(f"Cannot fit {slug.title()} range - {exc}")


def _overlay_samples(asset, path, file, name):
    slug = name.lower()
    field = asset.evalParm(f"multi_{slug}_field").strip()
    positions, rows, count, values, at_rest, total = _overlay_data(asset, path, file, field)
    if not len(rows):
        return None, "no samples in view", None
    components = 0
    label = "white"
    flat = False
    if values is not None:
        components = 1 if values.ndim == 1 else values.shape[1]
        reduction = _menu_token(asset, f"multi_{slug}_reduction")
        reduced = _reduce_array(values, reduction)
        low, high = asset.evalParmTuple(f"multi_{slug}_range")
        if not (math.isfinite(low) and math.isfinite(high)):
            raise ValueError("set a finite range")
        flat = abs(high - low) <= 1e-20
        ramp = asset.parm(f"multi_{slug}_ramp").evalAsRamp()
        invalid = asset.evalParmTuple("invalid_color")
        if flat:
            colors = np.tile(ramp.lookup(.5), (len(rows), 1))
            colors[~np.isfinite(reduced)] = invalid
        else:
            normalized = np.clip((reduced - low) / (high - low), 0.0, 1.0)
            colors = _sample_ramp_vectorized(ramp, normalized, np.isfinite(reduced), invalid)
        label = "Assigned sidesets" if field == "sidesets" else _field_label(field, components)
        if components > 1:
            suffix = ("norm" if reduction == "magnitude"
                      else reduction.upper() * (2 if components == 9 else 1))
            label += " " + suffix
        label += f" [{low:g}]" if flat else f" [{low:g}, {high:g}]"
    else:
        colors = np.ones((len(rows), 3))

    # Only the anchors enter the SOP. Avoid constructing millions of
    # auxiliary tets just to discard their faces. A reserved field prefix
    # prevents a scalar overlay from replacing a same-named primary vector.
    samples = dict(points=positions, cells={}, _field_name=field)
    block = _build_block_geometry(samples, name, slug, colors, values, components)
    limit = asset.evalParm("multi_marker_limit")
    density = min(total, limit) if limit else total
    # Each layer gets its own density adjustment. Clipping a slice or
    # hiding bodies must not change the size of the remaining symbols.
    budget = {"Surface": 1600, "Volume": 540, "Contact": 350, "Points": 250}
    scale = max(0.20, min(1., math.sqrt(budget[name] / density)))
    block.addAttrib(hou.attribType.Point, "readpvd_marker_scale", 1.)
    _set_floats(block.setPointFloatAttribValuesFromString, "readpvd_marker_scale",
                np.full(len(rows), scale))
    block.addAttrib(hou.attribType.Point, "readpvd_block_row", -1)
    block.setPointIntAttribValuesFromString(
        "readpvd_block_row", rows.astype(np.int32).tobytes())
    number = str(len(rows)) if len(rows) == count else f"{len(rows)}/{count}"
    rest = " (rest)" if at_rest else ""
    symbol = _OVERLAY_SYMBOLS[name] + rest
    return block, f"{number} {symbol} | {label}", (name, symbol, label, flat)


def cook_multi_blocks(node):
    """Build each optional layer independently and retain useful siblings."""
    geo = node.geometry()
    # Copy to Points still needs its piece key when no samples survive a
    # body filter or slice, or all secondary layers are currently hidden.
    geo.addAttrib(hou.attribType.Point, "pvd_block", "")
    asset = node.parent()
    path = asset.evalParm("PVD_file")
    wanted = _requested_overlays(asset)
    if not path or not wanted:
        return
    step = entry_index(asset)
    _take_ahead(asset, path, step, "layers", wanted)
    lines = []
    keys = []
    warnings = []
    for name in wanted:
        try:
            file = _frame_block_paths(path, step).get(name)
            if not file or not os.path.isfile(file):
                raise ValueError("unavailable at this step")
            block, status, key = _overlay_samples(asset, path, file, name)
            if block is not None:
                geo.merge(block)
                keys.append(key)
            lines.append(f"{name}  {status}")
        except (OSError, ET.ParseError, VtuParseError, ValueError, OverflowError,
                hou.OperationFailed) as exc:
            detail = " ".join(str(exc).split())[:125] or "unreadable block"
            warning = f"{name} skipped - {detail}"
            lines.append(warning)
            warnings.append(warning)
    _read_next(asset, path, step, "layers", wanted)
    geo.addAttrib(hou.attribType.Global, "readpvd_layer_status", "")
    geo.setGlobalAttribValue("readpvd_layer_status", "\n".join(lines))
    geo.addAttrib(hou.attribType.Global, "readpvd_layer_keys", "")
    geo.setGlobalAttribValue("readpvd_layer_keys", json.dumps(keys))
    if warnings:
        raise hou.NodeWarning("\n".join(warnings))


def multi_block_status(asset):
    """Read the same cook that supplies the view. No second file load."""
    primary = _source_block_token(asset)
    if not _requested_overlays(asset):
        return f"Primary only - {primary}"
    hou.frame()
    source = asset.node("multi_block_display")
    geo = source.geometry() if source else None
    status = (geo.attribValue("readpvd_layer_status") if geo is not None
              and geo.findGlobalAttrib("readpvd_layer_status") else "No samples")
    return f"Legend and probe - {primary}\n{status}"
