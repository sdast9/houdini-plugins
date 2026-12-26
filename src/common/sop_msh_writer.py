"""Write Houdini solid primitives as linear Gmsh 2.2 ASCII elements."""

import json
import os
import stat
import tempfile

import hou
import numpy as np


_SOP_VOLUME_TAGS = ("Entity", "entity", "subdomain")
_SOP_GMSH_FACES = {
    4: ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)),
    5: ((0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
        (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)),
}


def _sop_volume_tags(sop_geo, names):
    for name in names:
        attr = sop_geo.findPrimAttrib(name)
        if attr is not None and attr.dataType() == hou.attribData.Int \
                and attr.size() == 1 and not attr.isArrayType():
            return name, np.frombuffer(
                sop_geo.primIntAttribValuesAsString(name, int_type=hou.numericData.Int64),
                dtype=np.int64)
    return None, None


def _sop_physical_names(sop_geo, tags):
    """Keep names only when the user selected the original physical tag."""
    if sop_geo.findGlobalAttrib("msh_physical_names") is None:
        return {}
    try:
        names = json.loads(sop_geo.attribValue("msh_physical_names"))
    except (ValueError, TypeError):
        names = None
    if not isinstance(names, dict):
        raise hou.NodeError("Expected a JSON object in detail attribute msh_physical_names.")
    used = {}
    for tag in tags:
        if tag <= 0 or str(tag) not in names:
            continue
        name = names[str(tag)]
        if not isinstance(name, str) or any(ch in name for ch in ('"', '\n', '\r', '\0')):
            raise hou.NodeError(f"Invalid physical name for region {tag}. "
                                "Use a single line without double quotes.")
        used[tag] = name
    return used


def _orient_sop_cells(points, vertices, prims, element_type, orient):
    label = "tetrahedron" if element_type == 4 else "hexahedron"
    _, first, counts = np.unique(np.sort(vertices, axis=1), axis=0,
                                 return_index=True, return_counts=True)
    duplicates = np.flatnonzero(counts > 1)
    if len(duplicates):
        raise hou.NodeError(
            f"Duplicate {label} connectivity at primitive {prims[first[duplicates[0]]]}."
        )

    origin = points[vertices[:, 0]]
    second, third = (2, 3) if element_type == 4 else (3, 4)
    with np.errstate(over="ignore", invalid="ignore"):
        volume = np.einsum(
            "ij,ij->i",
            np.cross(points[vertices[:, 1]] - origin,
                     points[vertices[:, second]] - origin),
            points[vertices[:, third]] - origin)
    invalid = np.flatnonzero((volume == 0) | ~np.isfinite(volume))
    if len(invalid):
        raise hou.NodeError(
            f"Primitive {prims[invalid[0]]} is a degenerate {label} "
            "(zero or non-finite signed volume).")
    flipped = volume < 0
    uncertain = 0
    if element_type == 5:
        # A single corner determines the orientation of a regular hex but
        # misses folds. Check the entire trilinear map in that orientation.
        for start in range(0, len(vertices), 4096):
            span = slice(start, start + 4096)
            bad, unresolved = _hex_inversion_certificate(
                points[vertices[span]], np.sign(volume[span]))
            if bad.any():
                number = prims[start + np.flatnonzero(bad)[0]]
                raise hou.NodeError(f"Primitive {number} is a folded or degenerate "
                                    "hexahedron. Repair it before exporting.")
            uncertain += int(unresolved.sum())
    if orient:
        order = (0, 1, 3, 2) if element_type == 4 else (4, 5, 6, 7, 0, 1, 2, 3)
        vertices[flipped] = vertices[flipped][:, order]
    return vertices, int(flipped.sum()), uncertain


def _check_sop_skin(skin, cells):
    """Allow the faces emitted alongside the tets by Houdini's tet SOPs."""
    if not skin:
        return
    unmatched = dict(skin)
    for element_type, elements in cells.items():
        for vertices in elements:
            for face in _SOP_GMSH_FACES[element_type]:
                unmatched.pop(tuple(sorted(vertices[index] for index in face)), None)
            if not unmatched:
                return
    primitive = next(iter(unmatched.values()))
    raise hou.NodeError(
        f"Mixed geometry: polygon primitive {primitive} is not a face of a "
        "volume element. Isolate the solid tetrahedra or hexahedra in the Source SOP.")


def _bulk_sop_vertices(geo, volume_types):
    """Read a solid-only, single-family SOP in bulk on a private copy.

    Attribute Promote transfers each point number to its incident vertices.
    Mixed primitives, accompanying skin, small inputs, and unsupported verbs
    use the explicit primitive walk. Neither path mutates the incoming SOP.
    """
    count, points = geo.primCount(), geo.pointCount()
    if count < 256 or points > np.iinfo(np.int32).max:
        return None
    for kind, (element_type, arity) in volume_types.items():
        if geo.countPrimType(kind) == count:
            break
    else:
        return None
    name = "__polyfem_vertex_point"
    if geo.findPointAttrib(name) is not None or geo.findVertexAttrib(name) is not None:
        return None
    try:
        promote = hou.sopNodeTypeCategory().nodeVerb("attribpromote")
        if promote is None:
            return None
        src, dst = hou.Geometry(), hou.Geometry()
        src.merge(geo)
        src.addAttrib(hou.attribType.Point, name, 0)
        src.setPointIntAttribValuesFromString(name, np.arange(points, dtype=np.int32))
        # Point -> vertex, with one contributing point per vertex.
        promote.setParms({"inclass": 2, "outclass": 3, "inname": name, "method": 0})
        promote.execute(dst, [src])
        indices = np.frombuffer(dst.vertexIntAttribValuesAsString(name), dtype=np.int32)
    except hou.OperationFailed:
        return None
    if indices.size != arity * count:
        return None
    vertices = indices.reshape(count, arity).copy()
    invalid = np.any(np.diff(np.sort(vertices, axis=1), axis=1) == 0, axis=1)
    invalid |= (vertices.min(axis=1) < 0) | (vertices.max(axis=1) >= points)
    if invalid.any():
        number = np.flatnonzero(invalid)[0]
        raise hou.NodeError(f"Primitive {number} must reference {arity} distinct points.")
    if element_type == 5:
        vertices = vertices[:, (0, 1, 3, 2, 4, 5, 7, 6)]
    return element_type, vertices


def _write_sop_volume_msh(sop_geo, dst_path, *, allow_hexes=True, orient=True,
                          tag_attributes=_SOP_VOLUME_TAGS, allow_tag_zero=False,
                          tag_attribute="", preview=False):
    """Validate once for both preview and export. Only export touches disk."""
    if not sop_geo.intrinsicValue("pointcount"):
        raise hou.NodeError("Source SOP has no points.")
    points = np.frombuffer(
        sop_geo.pointFloatAttribValuesAsString("P", float_type=hou.numericData.Float64),
        dtype=np.float64).reshape(-1, 3)
    invalid_points = np.flatnonzero(~np.isfinite(points).all(axis=1))
    if len(invalid_points):
        raise hou.NodeError(f"Point {invalid_points[0]} has a non-finite position.")

    tag_name, tags = _sop_volume_tags(
        sop_geo, (tag_attribute,) if tag_attribute else tag_attributes)
    if tag_attribute and tags is None:
        raise hou.NodeError(f"Region Attribute {tag_attribute!r} must be a scalar "
                            "integer primitive attribute. Choose auto to use defaults.")
    min_tag = 0 if allow_tag_zero else 1
    volume_types = {hou.primType.Tetrahedron: (4, 4)}
    if allow_hexes:
        volume_types[hou.primType.Hexahedron] = (5, 8)
    shapes = "tetrahedra or hexahedra" if allow_hexes else "tetrahedra"
    cells = {4: [], 5: []}
    prims = {4: [], 5: []}
    rows, skin = [], []
    bulk = _bulk_sop_vertices(sop_geo, volume_types)
    if bulk is not None:
        element_type, vertices = bulk
        n_elements = len(vertices)
        cells[element_type] = vertices
        prims[element_type] = range(n_elements)
        group_tags = np.unique(tags).tolist() if tags is not None else [min_tag]
        bulk_type = element_type
        rows = ((bulk_type, i, int(tags[i]) if tags is not None else min_tag)
                for i in range(n_elements))
    else:
        for prim in sop_geo.prims():
            number, kind = prim.number(), prim.type()
            if kind == hou.primType.Polygon:
                if prim.isClosed() and prim.numVertices() in (3, 4):
                    corners = tuple(sorted(vertex.point().number() for vertex in prim.vertices()))
                else:
                    # A polygon of any arity is a surface, but only a full triangle
                    # or quad can be a face of one of the supported solid elements.
                    corners = (number,)
                skin.append((corners, number))
                continue
            if kind not in volume_types:
                raise hou.NodeError(
                    f"Unsupported primitive {number} ({kind}). Isolate the {shapes} "
                    "in the source geometry.")
            element_type, arity = volume_types[kind]
            vertices = [vertex.point().number() for vertex in prim.vertices()]
            if len(set(vertices)) != arity or len(vertices) != arity \
                    or min(vertices) < 0 or max(vertices) >= len(points):
                raise hou.NodeError(f"Primitive {number} must reference {arity} distinct points.")
            if element_type == 5:
                vertices = [vertices[index] for index in (0, 1, 3, 2, 4, 5, 7, 6)]
            tag = int(tags[number]) if tags is not None else min_tag
            rows.append((element_type, len(cells[element_type]), tag))
            cells[element_type].append(vertices)
            prims[element_type].append(number)

        if not rows:
            if skin:
                raise hou.NodeError(
                    f"Source SOP contains surface polygons and no {shapes}. "
                    "Use Tet Conform or Tet Embed to create a solid tetrahedral mesh.")
            raise hou.NodeError(f"Source SOP has no {shapes}.")

        n_elements = len(rows)
        group_tags = sorted({tag for _, _, tag in rows})
    _check_sop_skin(skin, cells)
    n_negative = n_uncertain = 0
    for cell_type, elements in cells.items():
        if len(elements):
            vertices, negatives, uncertain = _orient_sop_cells(
                points, np.asarray(elements), prims[cell_type], cell_type, orient)
            cells[cell_type] = vertices if preview else vertices.tolist()
            n_negative += negatives
            n_uncertain += uncertain

    shift = max(0, min_tag - group_tags[0])
    if group_tags[-1] + shift > np.iinfo(np.int32).max:
        raise hou.NodeError("Volume tags exceed the Gmsh integer range after shifting.")
    physical_names = {}
    if tag_attribute == "msh_physical_tag":
        if shift:
            raise hou.NodeError("Original msh_physical_tag values must be nonnegative.")
        physical_names = _sop_physical_names(sop_geo, group_tags)
    stats = {"n_points": len(points), "n_tets": len(cells[4]), "n_hexes": len(cells[5]),
             "n_groups": len(group_tags), "n_skin": len(skin), "n_negative": n_negative,
             "n_uncertain": n_uncertain, "n_names": len(physical_names),
             "tag_attribute": tag_name, "tag_shift": shift,
             "tags": [tag + shift for tag in group_tags[:8]]}
    if preview:
        return stats
    # The standalone writer has always numbered geometrical entities by class.
    # For PolyFEM keep the existing equal physical and geometrical tags.
    geom_tags = {tag: index for index, tag in enumerate(group_tags, 1)} \
        if allow_tag_zero else {tag: tag + shift for tag in group_tags}

    dst_path = os.path.abspath(dst_path)
    directory = os.path.dirname(dst_path)
    os.makedirs(directory, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".write_msh_", dir=directory) as stage:
        candidate = os.path.join(stage, os.path.basename(dst_path))
        with open(candidate, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n")
            if physical_names:
                handle.write(f"$PhysicalNames\n{len(physical_names)}\n")
                for tag, name in physical_names.items():
                    handle.write(f'3 {tag} "{name}"\n')
                handle.write("$EndPhysicalNames\n")
            handle.write(f"$Nodes\n{len(points)}\n")
            for start in range(0, len(points), 16384):
                for index, (x, y, z) in enumerate(points[start:start + 16384].tolist(), start + 1):
                    handle.write(f"{index} {x!r} {y!r} {z!r}\n")
            handle.write(f"$EndNodes\n$Elements\n{n_elements}\n")
            for eid, (element_type, index, tag) in enumerate(rows, 1):
                vertices = " ".join(str(vertex + 1) for vertex in cells[element_type][index])
                handle.write(f"{eid} {element_type} 2 {tag + shift} {geom_tags[tag]} {vertices}\n")
            handle.write("$EndElements\n")
        if os.path.isfile(dst_path) and not os.path.islink(dst_path):
            os.chmod(candidate, stat.S_IMODE(os.stat(dst_path).st_mode) & 0o777)
        os.replace(candidate, dst_path)
    return stats
