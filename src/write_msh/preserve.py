"""Source-preserving export. Never infer unrepresented Gmsh data from the viewport."""

import hashlib


def _writer_text(geo, name):
    if geo.findGlobalAttrib(name) is None:
        raise hou.NodeError(f"Missing {name}. Reload with MSH Reader 3.0, or use a linear export.")
    return geo.attribValue(name)


def _writer_ids(geo):
    attr = geo.findPointAttrib("msh_pt_id")
    if (attr is None or attr.dataType() != hou.attribData.Int
            or attr.size() != 1 or attr.isArrayType()):
        raise hou.NodeError("Keep the original scalar integer msh_pt_id on every point.")
    ids = np.frombuffer(geo.pointIntAttribValuesAsString(
        "msh_pt_id", int_type=hou.numericData.Int64), dtype=np.int64)
    if not len(ids) or ids.min() < 1 or len(np.unique(ids)) != len(ids):
        raise hou.NodeError("msh_pt_id must contain unique positive Gmsh node tags.")
    return ids


def _writer_p(geo):
    xyz = np.frombuffer(geo.pointFloatAttribValuesAsString(
        "P", float_type=hou.numericData.Float64), dtype=np.float64).reshape(-1, 3)
    if not len(xyz) or not np.isfinite(xyz).all():
        raise hou.NodeError("The input needs finite point positions.")
    return xyz


def _check_original_topology(geo, mesh, ids, dim):
    """Validate the exact linear representation MSH Reader exposed.

    A point reorder is safe because IDs travel with points. Primitive order
    and physical IDs matter for PolyFEM selection and defaults.
    """
    cells = mesh["cells"]
    primary = {3: ("tet", "hex"), 2: ("tri", "quad"), 1: ("line",)}[dim]
    families = [name for name in primary if name in cells]
    if not families:
        raise hou.NodeError("No supported primary elements in the original mesh.")
    shift = int(min(cells[f]["entity"].min() for f in families) <= 0)
    boundaries = bool(_writer_text(geo, "msh_imported_surfaces"))
    if boundaries:
        families.extend(f for f in {3: ("tri", "quad"), 2: ("line",)}.get(dim, ()) if f in cells)
    for dimension, label in ((dim, "msh_physical_names"), (dim - 1, "msh_surface_physical_names")):
        original = {str(tag): value for (d, tag), value in mesh["physical_names"].items()
                    if d == dimension and d >= 1}
        if original != json.loads(_writer_text(geo, label)):
            raise hou.NodeError(f"{label} changed. Use a linear export for edited names.")
    attributes = {}
    for name in ("msh_physical_tag", "Entity", "surface_entity", "is_volume", "msh_element_order"):
        _, value = _sop_volume_tags(geo, (name,))
        if value is None and name != "surface_entity":
            raise hou.NodeError(f"Missing original primitive attribute {name}. Reload the reader.")
        attributes[name] = value

    count = geo.primCount()
    bulk = _bulk_sop_vertices(geo, {hou.primType.Tetrahedron: (4, 4),
                                    hou.primType.Hexahedron: (5, 8)})
    walk = None if bulk is not None else iter(geo.iterPrims())
    offset = 0
    for family in families:
        primary_cell = family in primary
        part = cells[family]
        select = slice(None) if primary_cell else part["entity"] != 0
        physical = part["entity"][select]
        if not len(physical):
            continue
        stop = offset + len(physical)
        if stop > count:
            raise hou.NodeError("Original mesh primitives are missing. Check upstream edits.")
        sl = slice(offset, stop)
        expected = {"msh_physical_tag": physical, "is_volume": int(primary_cell),
                    "msh_element_order": part["order"][select] if primary_cell else -1}
        if primary_cell:
            expected["Entity"] = physical + shift
        else:
            expected["surface_entity"] = physical
        for name, want in expected.items():
            if attributes[name] is None or not np.all(attributes[name][sl] == want):
                raise hou.NodeError(f"Original {name} or element order changed. Use a linear export for edits.")
        expected_ids = mesh["node_tags"][part["corners"][select]]
        if family == "tet":
            expected_ids = expected_ids[:, (1, 2, 3, 0)]
        elif family == "hex" and bulk is None:
            expected_ids = expected_ids[:, (0, 1, 3, 2, 4, 5, 7, 6)]
        elif primary_cell and family == "tri":
            expected_ids = expected_ids[:, (0, 2, 1)]
        elif primary_cell and family == "quad":
            expected_ids = expected_ids[:, (0, 3, 2, 1)]
        if bulk is not None:
            kind, conn = bulk
            if family != {4: "tet", 5: "hex"}[kind] or not np.array_equal(ids[conn[sl]], expected_ids):
                raise hou.NodeError("Original element connectivity changed. Use a linear export for edits.")
        else:
            kind = {"tet": hou.primType.Tetrahedron, "hex": hou.primType.Hexahedron}.get(
                family, hou.primType.Polygon)
            for index, row in enumerate(expected_ids, offset):
                prim = next(walk)
                if (prim.type() != kind or (kind == hou.primType.Polygon
                        and prim.isClosed() != (family != "line"))
                        or tuple(ids[v.point().number()] for v in prim.vertices()) != tuple(row)):
                    raise hou.NodeError(f"Original connectivity changed at primitive {index}. "
                                        "Use a linear export for edits.")
        offset = stop
    if offset != count:
        raise hou.NodeError("Unexpected extra primitives. Keep the reader's original topology.")


def _write_verified_bytes(path, data):
    dest = os.path.abspath(path)
    directory = os.path.dirname(dest)
    os.makedirs(directory, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".write_msh_", dir=directory) as stage:
        tmp = os.path.join(stage, "verified.msh")
        with open(tmp, "wb") as handle:
            handle.write(data)
        with open(tmp, "rb") as handle:
            if hashlib.file_digest(handle, "sha256").digest() != hashlib.sha256(data).digest():
                raise hou.NodeError("Mesh verification failed before publication.")
        os.chmod(tmp, _destination_mode(dest, directory))
        os.replace(tmp, dest)


def _protect_mesh_path(geo, path, relocated=""):
    if not path:
        return
    original = geo.attribValue("msh_source_path") if geo.findGlobalAttrib("msh_source_path") is not None else ""
    for source in (original, relocated):
        if source and (os.path.realpath(source) == os.path.realpath(path)
                       or (os.path.exists(path) and os.path.isfile(source)
                           and os.path.samefile(path, source))):
            raise hou.NodeError("Choose a different destination to protect the original MSH file.")


def _verified_source(node, geo):
    source = node.evalParm("source_override").strip() or _writer_text(geo, "msh_source_path")
    expected = _writer_text(geo, "msh_source_sha256")
    if not os.path.isfile(source):
        raise hou.NodeError("Original mesh unavailable. Select the same file in Relocated Source.")
    with open(source, "rb") as handle:
        data = handle.read()
    if hashlib.sha256(data).hexdigest() != expected:
        raise hou.NodeError("The source changed since import. Reload it or choose a matching copy.")
    return data


def _preserve_msh(node, geo, path):
    _protect_mesh_path(geo, path, node.evalParm("source_override").strip())
    data = _verified_source(node, geo)
    mesh = _read_msh_data(data)
    cells = mesh["cells"]
    dim = max(FAMILY_DIMENSION[k] for k in cells)
    ids = _writer_ids(geo)
    order = np.argsort(ids)
    original_ids = mesh["node_tags"]
    if not np.array_equal(ids[order], np.sort(original_ids)):
        raise hou.NodeError("Node tags differ from the source. Keep all nodes, including higher-order nodes.")
    _check_original_topology(geo, mesh, ids, dim)
    incoming = _writer_p(geo)[order[np.searchsorted(ids[order], original_ids)]]
    original = mesh["points"]
    # Restore the full precision of every untouched coordinate. An unchanged
    # file is copied byte for byte, including higher orders and extra sections.
    changed = incoming != original.astype(np.float32).astype(np.float64)
    moved = int(np.any(changed, axis=1).sum())
    curved = any(GMSH_ELEM_TYPES[t][1] != GMSH_ELEM_TYPES[t][2]
                 for c in cells.values() for t in c["gmsh_types"])
    if moved:
        if not node.evalParm("move_nodes"):
            raise hou.NodeError(f"{moved:,} positions changed. Enable Update Positions to export "
                                "a moved linear solid, or connect the unchanged reader.")
        if curved or dim != 3 or "pyramid" in cells or "prism" in cells:
            raise hou.NodeError("Position updates require linear tetrahedra or hexahedra. "
                                "Preserve other and higher-order meshes unchanged.")
        sections, version, binary, _ = _scan_sections(data)
        if version == "4.1":
            block = data[slice(*sections["Nodes"])]
            if binary:
                source_nodes = _BinarySection(memoryview(block), "Nodes", binary)
                parametric = any(coords.shape[1] != 3 for _, coords in _v41_binary_nodes(
                    source_nodes, expected_count=len(incoming)))
            else:
                parametric = any(int(header[2]) for header, *_ in _v41_ascii_node_blocks(block.split()))
            if parametric:
                raise hou.NodeError("Parametric nodes need updated CAD coordinates. Export unchanged.")
        if any(b"$" + name in data for name in (b"Periodic", b"Parametrizations", b"PartitionedEntities",
                                                 b"GhostElements", b"NodeData", b"ElementData", b"ElementNodeData")):
            raise hou.NodeError("This file includes position-dependent metadata. Export it unchanged "
                                "or update that data in Gmsh.")
        xyz = np.where(changed, incoming, original)
        for family, kind in (("tet", 4), ("hex", 5)):
            if family in cells:
                conn = cells[family]["corners"]
                _, inverted, uncertain = _orient_sop_cells(xyz, conn, range(len(conn)), kind, False)
                if inverted or uncertain:
                    raise hou.NodeError("The moved mesh has inverted or uncertain elements. "
                                        "Repair them before saving.")
        data = _move_node_data(data, xyz)
        reread = _read_msh_data(data)
        if (not np.array_equal(reread["points"], xyz)
                or not np.array_equal(reread["node_tags"], original_ids)):
            raise hou.NodeError("Moved node identity or precision check failed.")
    labels = sorted({int(t) for f, c in cells.items() if FAMILY_DIMENSION[f] == dim
                     for t in np.unique(c["entity"])})
    stats = dict(mode="preserve", n_points=len(ids), n_groups=len(labels),
                 n_names=len(mesh["physical_names"]), tags=labels[:8], n_moved=moved,
                 n_tets=len(cells["tet"]["corners"]) if "tet" in cells else 0,
                 n_hexes=len(cells["hex"]["corners"]) if "hex" in cells else 0,
                 version=mesh["version"], curved=curved, source_sha256=_writer_text(geo, "msh_source_sha256"),
                 sha256=hashlib.sha256(data).hexdigest())
    if path is not None:
        _write_verified_bytes(path, data)
    return stats
