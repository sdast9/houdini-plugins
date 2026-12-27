"""Discrete linear elements in MSH 4.1 binary, with separate surface and volume tags."""

import io


def _boundary_names(geo, tags):
    if geo.findGlobalAttrib("msh_surface_physical_names") is None:
        return {}
    names = json.loads(geo.attribValue("msh_surface_physical_names"))
    if not isinstance(names, dict):
        raise hou.NodeError("Expected a JSON object in msh_surface_physical_names.")
    result = {}
    for tag in tags:
        if tag <= 0 or str(tag) not in names:
            continue
        value = names[str(tag)]
        if not isinstance(value, str) or any(c in value for c in ('"', '\r', '\n', '\0')):
            raise hou.NodeError(f"Invalid physical surface name for tag {tag}.")
        result[tag] = value
    return result


def _solid_parts(geo):
    kinds = {hou.primType.Tetrahedron: (4, 4), hou.primType.Hexahedron: (5, 8)}
    bulk = _bulk_sop_vertices(geo, kinds)
    if bulk is not None:
        kind, conn = bulk
        return {kind: (conn, np.arange(len(conn)))}
    indices, owners = {}, {}
    for prim in geo.iterPrims():
        p = prim.number()
        typ = prim.type()
        row = [v.point().number() for v in prim.vertices()]
        if typ in kinds:
            kind, width = kinds[typ]
        elif typ == hou.primType.Polygon and prim.isClosed() and len(row) in (3, 4):
            width = len(row)
            kind = width - 1
        else:
            raise hou.NodeError(f"Unsupported primitive {p}. Use tets, hexes and their boundary faces.")
        if len(row) != width or len(set(row)) != width:
            raise hou.NodeError(f"Primitive {p} must reference {width} distinct points.")
        if kind == 5:
            row = [row[j] for j in (0, 1, 3, 2, 4, 5, 7, 6)]
        indices.setdefault(kind, []).append(row)
        owners.setdefault(kind, []).append(p)
    if not (indices.keys() & {4, 5}):
        raise hou.NodeError("Connect a solid mesh with tetrahedra or hexahedra.")
    return {k: (np.asarray(v, dtype=np.int64), np.asarray(owners[k])) for k, v in indices.items()}


def _check_tagged_faces(parts):
    """A boundary polygon must belong to exactly one full solid face."""
    wanted = {}
    for kind in (2, 3):
        if kind in parts:
            for row, p in zip(*parts[kind]):
                key = tuple(sorted(row))
                if key in wanted:
                    raise hou.NodeError(f"Duplicate boundary polygon at primitive {p}.")
                wanted[key] = [int(p), 0]
    if not wanted:
        return
    for kind in (4, 5):
        if kind in parts:
            for row in parts[kind][0]:
                for face in _SOP_GMSH_FACES[kind]:
                    key = tuple(sorted(row[i] for i in face))
                    if key in wanted:
                        wanted[key][1] += 1
    for p, count in wanted.values():
        if count != 1:
            raise hou.NodeError(f"Polygon primitive {p} matches {count} solid faces. "
                                "Use only external triangular or quadrilateral faces.")


def _encode_discrete(points, ids, blocks, names):
    """One discrete entity per physical group. A shared node is emitted once."""
    buf = io.BytesIO()
    def line(text):
        buf.write((text + "\n").encode("utf-8"))
    def put(fmt, *args):
        buf.write(struct.pack("<" + fmt, *args))
    line("$MeshFormat")
    line("4.1 1 8")
    put("i", 1)
    line("\n$EndMeshFormat")
    if names:
        line("$PhysicalNames")
        line(str(len(names)))
        for (d, tag), title in sorted(names.items()):
            line(f'{d} {tag} "{title}"')
        line("$EndPhysicalNames")
    entities = {}
    for d, tag, kind, conn in blocks:
        entities.setdefault((d, tag), []).append(conn.reshape(-1))
    keys = sorted(entities)
    serial = {key: j for j, key in enumerate(keys, 1)}
    owner = np.full(len(points), -1, dtype=np.int32)
    node_blocks = []
    line("$Entities")
    put("QQQQ", 0, 0, sum(d == 2 for d, _ in keys), sum(d == 3 for d, _ in keys))
    for d, tag in keys:
        code = serial[d, tag]
        rows = np.unique(np.concatenate(entities[d, tag]))
        xyz = points[rows]
        put("i6dQ", code, *xyz.min(axis=0), *xyz.max(axis=0), int(tag > 0))
        if tag > 0:
            put("i", tag)
        put("Q", 0)
        own = rows[owner[rows] == -1]
        if len(own):
            owner[own] = code
            node_blocks.append((d, code, own))
    if (owner < 0).any():
        raise hou.NodeError("The mesh contains unreferenced or higher-order nodes. "
                            "Choose Preserve Original MSH or remove unused points explicitly.")
    line("\n$EndEntities")
    line("$Nodes")
    put("QQQQ", len(node_blocks), len(points), ids.min(), ids.max())
    for d, code, rows in node_blocks:
        put("iiiQ", d, code, 0, len(rows))
        buf.write(ids[rows].astype("<u8", copy=False).tobytes())
        buf.write(points[rows].astype("<f8", copy=False).tobytes())
    line("\n$EndNodes")
    line("$Elements")
    total = sum(len(conn) for _, _, _, conn in blocks)
    put("QQQQ", len(blocks), total, 1, total)
    start = 1
    for d, tag, kind, conn in blocks:
        put("iiiQ", d, serial[d, tag], kind, len(conn))
        numbered = np.empty((len(conn), conn.shape[1] + 1), dtype="<u8")
        numbered[:, 0] = np.arange(start, start + len(conn))
        numbered[:, 1:] = ids[conn]
        buf.write(numbered.tobytes())
        start += len(conn)
    line("\n$EndElements")
    return buf.getvalue()


def _check_discrete(data, points, ids, blocks, names):
    actual = _read_msh_data(data)
    order = np.argsort(ids)
    other = np.argsort(actual["node_tags"])
    if (not np.array_equal(actual["node_tags"][other], ids[order])
            or not np.array_equal(actual["points"][other], points[order])
            or actual["physical_names"] != names):
        raise hou.NodeError("MSH 4.1 node and physical name verification failed.")
    offsets = {family: 0 for family in actual["cells"]}
    for _, tag, kind, conn in blocks:
        family = GMSH_ELEM_TYPES[kind][0]
        start = offsets[family]
        stop = start + len(conn)
        cell = actual["cells"][family]
        if (not np.all(cell["entity"][start:stop] == tag)
                or not np.array_equal(actual["node_tags"][cell["corners"][start:stop]], ids[conn])):
            raise hou.NodeError(f"MSH 4.1 {family} tag and connectivity verification failed.")
        offsets[family] = stop
    if any(offsets[k] != len(v["corners"]) for k, v in actual["cells"].items()):
        raise hou.NodeError("MSH 4.1 element count verification failed.")


def _tagged_positions(node, geo, points, ids):
    """Restore only components that still match the import, by original node tag."""
    if not node.evalParm("source_precision"):
        return points, None
    if geo.findGlobalAttrib("msh_source_sha256") is None:
        if node.evalParm("source_override").strip():
            raise hou.NodeError("No source identity. Connect MSH Reader or clear Relocated Source.")
        return points, None
    if geo.findPointAttrib("msh_pt_id") is None:
        raise hou.NodeError("Keep msh_pt_id to recover original coordinates, or turn off "
                            "Use Original Precision to export the current positions.")
    mesh = _read_msh_data(_verified_source(node, geo))
    tags = mesh["node_tags"]
    order = np.argsort(tags)
    sorted_tags = tags[order]
    indices = np.searchsorted(sorted_tags, ids)
    indices = np.minimum(indices, len(tags) - 1)
    matched = sorted_tags[indices] == ids
    original = mesh["points"][order[indices]]
    # Houdini P stores the reader's coordinates at single precision. Never
    # apply a proximity tolerance to deliberate edits, even on another axis.
    keep = matched[:, None] & (points == original.astype(np.float32))
    return np.where(keep, original, points), int(keep.sum())


def _tagged_msh(node, geo, path):
    if (geo.findGlobalAttrib("msh_source_boundary_count") is not None
            and geo.attribValue("msh_source_boundary_count")
            and not _writer_text(geo, "msh_imported_surfaces")):
        raise hou.NodeError("This source has tagged faces which are not loaded. Turn on "
                            "Import Physical Surfaces in MSH Reader or use Preserve Original MSH.")
    _protect_mesh_path(geo, path, node.evalParm("source_override").strip())
    points = _writer_p(geo)
    ids = (_writer_ids(geo) if geo.findPointAttrib("msh_pt_id") is not None
           else np.arange(1, len(points) + 1, dtype=np.int64))
    if ids.max() >= np.iinfo(np.int32).max:
        raise hou.NodeError("Use node tags below 2147483647 for PolyFEM.")
    points, original_components = _tagged_positions(node, geo, points, ids)
    parts = _solid_parts(geo)
    _check_tagged_faces(parts)
    choice = node.evalParm("tag_attribute").strip()
    choices = (("msh_physical_tag", "class", *_SOP_VOLUME_TAGS)
               if choice in ("", "auto") else (choice,))
    attr, volume = _sop_volume_tags(geo, choices)
    if attr is None and choice not in ("", "auto"):
        raise hou.NodeError(f"Choose a scalar integer region attribute. Cannot use {choice!r}.")
    _, surface = _sop_volume_tags(geo, ("surface_entity", "msh_physical_tag"))
    orient = bool(node.evalParm("flip"))
    groups = {2: set(), 3: set()}
    negative = uncertain = 0
    blocks = []
    for kind, (conn, indices) in sorted(parts.items()):
        d = 3 if kind in (4, 5) else 2
        if d == 3:
            conn, n, u = _orient_sop_cells(points, conn, indices, kind, orient)
            negative += n
            uncertain += u
        source = volume if d == 3 else surface
        tags = source[indices] if source is not None else np.zeros(len(conn), dtype=np.int64)
        if tags.min() < 0 or tags.max() > np.iinfo(np.int32).max:
            raise hou.NodeError("Use nonnegative 32-bit physical tags for solids and boundaries.")
        order = np.argsort(tags, kind="stable")
        for group in np.split(order, 1 + np.flatnonzero(np.diff(tags[order]))):
            tag = int(tags[group[0]])
            groups[d].add(tag)
            blocks.append((d, tag, kind, conn[group]))
    regions = _sop_physical_names(geo, groups[3]) if attr == "msh_physical_tag" else {}
    patches = _boundary_names(geo, groups[2])
    names = {(3, k): v for k, v in regions.items()}
    names.update({(2, k): v for k, v in patches.items()})
    data = _encode_discrete(points, ids, blocks, names)
    _check_discrete(data, points, ids, blocks, names)
    if path is not None:
        _write_verified_bytes(path, data)
    counts = {kind: len(conn) for kind, (conn, _) in parts.items()}
    return dict(mode="tagged", n_points=len(points), n_groups=len(groups[3]),
                original_components=original_components,
                n_tets=counts.get(4, 0), n_hexes=counts.get(5, 0), n_negative=negative,
                n_uncertain=uncertain, n_skin=counts.get(2, 0) + counts.get(3, 0),
                n_names=len(regions), n_surface_names=len(patches), tag_attribute=attr,
                tags=sorted(groups[3])[:8], tag_shift=0, sha256=hashlib.sha256(data).hexdigest())
