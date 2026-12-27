# MSH_Reader 3.0 cook logic.
#
# The heavy lifting happens in two stages:
#   1. this module (called from the internal Python SOP): native numpy MSH
#      parse -> bulk points + detail connectivity/entity arrays
#   2. a detail VEX wrangle downstream builds tet/hex/poly/line prims from the
#      arrays (compiled, ~1M prims/s) and prim wrangles add ElementNum,
#      centroid in parallel.
#
# Attribute contract (matches MSH_Reader 2.2):
#   point  msh_pt_id   original gmsh node tag (int)
#   prim   Entity      physical volume tag (3D groups; +1 shift if any 0)
#   prim   ElementNum  sequential element number
#   prim   centroid    element centroid (vector)
#   prim   msh_physical_tag  the element's physical tag as written in the file
#                      (0 = no physical group), without the Entity shift
#   detail msh_physical_names  JSON {"<tag>": "<name>"} of the primary
#                      dimension's $PhysicalNames (empty object if none)
#   detail msh_duplicate_elements  primary elements an MSH 2.2 file wrote
#                      more than once (once per physical group) and that were
#                      loaded once; PolyFEM reads every copy and stops
# New in 3.0: 2D and 1D meshes are emitted as primary elements. Optional
#   lower-dimensional physical groups in 3D are imported as boundary polys
#   with prim surface_entity (enables gmsh-authored sidesets downstream).

import hashlib
import json
import os
import re

import numpy as np

import hou

FAMILY_DIM = {
    "point": 0, "line": 1, "tri": 2, "quad": 2,
    "tet": 3, "hex": 3, "prism": 3, "pyramid": 3,
}
PRIMARY_FAMILIES = {
    1: ("line",),
    2: ("tri", "quad"),
    3: ("tet", "hex"),
}
# Primary element types recognized by PolyFEM's MshReader.cpp.
POLYFEM_GMSH_TYPES = {2, 9, 21, 23, 25, 3, 10, 4, 11, 29, 30, 31, 5, 12, 6, 7}


def _sanitize_group_name(prefix, tag, name):
    """Build a valid Houdini group name from a physical group tag and name."""
    raw = name.strip() if name else str(int(tag))
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw).strip("_")
    if not cleaned:
        cleaned = str(int(tag))
    return f"{prefix}_{cleaned}"


def _group_names(prefix, dim, tags, names):
    by_base = {}
    for tag in sorted(tags):
        base = _sanitize_group_name(prefix, tag, names.get((dim, tag), ""))
        by_base.setdefault(base, []).append(tag)
    taken = set(by_base)
    resolved = {}
    notes = []
    for base, members in by_base.items():
        if len(members) == 1:
            resolved[members[0]] = base
            continue
        for tag in members:
            unique = f"{base}_{tag}"
            while unique in taken:
                unique += "_"
            taken.add(unique)
            resolved[tag] = unique
        mapping = ", ".join(f"tag {tag} → {resolved[tag]}" for tag in members)
        notes.append(f"Disambiguated {dim}D physical group name {base}: {mapping}")
    return resolved, notes


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _tet_volume6(xyz):
    edges = xyz[:, 1:] - xyz[:, :1]
    return _dot(np.cross(edges[:, 0], edges[:, 1]), edges[:, 2])


def _surface_normals(family, xyz):
    if family == "tri":
        return np.cross(xyz[:, 1:2] - xyz[:, :1], xyz[:, 2:3] - xyz[:, :1])
    # Bilinear quad Jacobian normals at its four corners in Gmsh order.
    edges = np.roll(xyz, -1, axis=1) - xyz
    return np.cross(np.roll(edges, 1, axis=1), edges)


def _rounded_damage(family, original, rounded, tet_volume):
    if family == "tet":
        valid = np.isfinite(tet_volume) & (tet_volume > 0.0)
        signed = _tet_volume6(rounded)
    elif family == "line":
        edge = original[:, 1] - original[:, 0]
        valid = _dot(edge, edge) > 0.0
        signed = _dot(edge, rounded[:, 1] - rounded[:, 0])
    else:
        normals = _surface_normals(family, original)
        reference = normals.sum(axis=1, keepdims=True)
        valid = (_dot(normals, reference) > 0.0).all(axis=1)
        signed = _dot(_surface_normals(family, rounded), reference).min(axis=1)
    return valid & (~np.isfinite(signed) | (signed <= 0.0))


def _primary_quality(points, cells, primary, groups=None):
    """Record sparse indices in build_prims order, never in MSH file order."""
    def collect(name, mask, start):
        if groups is not None and mask.any():
            groups.setdefault(name, []).extend((start + np.flatnonzero(mask)).tolist())

    inverted_tets = roundoff_damage = offset = 0
    # Only coordinates are rounded. Evaluate geometry in float64 in both
    # passes so the second pass isolates the effect of storing Houdini P.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        rounded_points = points.astype(np.float32)
        for family in primary:
            corners = cells[family]["corners"]
            for start in range(0, len(corners), 65536):
                indices = corners[start:start + 65536]
                original = points[indices]
                tet_volume = None
                if family == "tet":
                    tet_volume = _tet_volume6(original)
                    invalid = ~np.isfinite(tet_volume) | (tet_volume <= 0.0)
                    inverted_tets += np.count_nonzero(invalid)
                    collect("invalid", invalid, offset + start)
                elif family == "hex":
                    orientation = np.ones(len(indices))
                    invalid, uncertain = _hex_inversion_certificate(original, orientation)
                    collect("invalid", invalid, offset + start)
                    collect("uncertain", uncertain, offset + start)
                rounded = rounded_points[indices].astype(np.float64)
                if np.array_equal(original, rounded):
                    continue
                if family == "hex":
                    damaged, _ = _hex_inversion_certificate(rounded, orientation)
                    damaged &= ~(invalid | uncertain)
                else:
                    damaged = _rounded_damage(family, original, rounded, tet_volume)
                roundoff_damage += np.count_nonzero(damaged)
                collect("precision", damaged, offset + start)
            offset += len(corners)
    return inverted_tets, roundoff_damage


def _load_error(inner):
    errors = inner.errors()
    detail = errors[0].strip().splitlines()[-1] if errors else "Check the file path and format."
    return f"Mesh failed to load. {detail}"


def mesh_summary_text(node):
    """Read-only Mesh Summary string for the MSH Reader parameter pane."""
    path = node.evalParm("File").strip()
    for name in ("import_surfaces", "create_groups", "inspect_shape", "shape_threshold"):
        if node.parm(name) is not None:
            node.evalParm(name)
    if not path:
        return "Select a .msh file."
    inner = node.node("read_msh")
    if inner is None:
        return "Not loaded yet."
    try:
        if inner.needsToCook():
            inner.cook(force=False)
        geo = inner.geometry()
        if geo is not None and geo.findGlobalAttrib("msh_summary") is not None:
            summary = str(geo.attribValue("msh_summary"))
            if geo.findGlobalAttrib("__msh_sj") is not None:
                limit = node.evalParm("shape_threshold")
                sj = np.array(geo.attribValue("__msh_sj"), dtype=np.float32)
                ratio = np.array(geo.attribValue("__msh_ratio"), dtype=np.float32)
                count = np.count_nonzero((sj < limit) | (ratio < limit))
                summary += f"\n{count:,} below {limit:g} in msh_low_quality (either metric)"
            return summary
    except hou.Error:
        pass
    return _load_error(inner)


def mesh_report(kwargs):
    """Show the whole summary independent of parameter pane width."""
    node = kwargs["node"]
    summary = mesh_summary_text(node)
    text = summary + "\n\n" + node.evalParm("File")
    if hou.isUIAvailable():
        choice = hou.ui.displayMessage(summary, title="Mesh Report", details=node.evalParm("File"),
                                       buttons=("Close", "Copy Report"),
                                       default_choice=0, close_choice=0)
        if choice == 1:
            hou.ui.copyTextToClipboard(text)
    else:
        print(text)
    return text


def _polyfem_compatibility_warnings(cells, mesh_dim, max_tag):
    warnings = []
    primary_types = {etype for family, cell in cells.items()
                     if FAMILY_DIM[family] == mesh_dim
                     for etype in cell["gmsh_types"]}
    unsupported = sorted(primary_types - POLYFEM_GMSH_TYPES)
    if unsupported:
        types = ", ".join(f"{etype} ({GMSH_ELEM_TYPES[etype][0]}{GMSH_ELEM_TYPES[etype][1]})"
                          for etype in unsupported)
        consequence = ("PolyFEM will skip these elements."
                       if primary_types & POLYFEM_GMSH_TYPES else
                       "PolyFEM will reject this mesh because it has no supported primary elements.")
        warnings.append(
            f"PolyFEM's MshReader does not support primary Gmsh element type(s) {types}. "
            + consequence)
    if max_tag == _INT32_MAX:
        warnings.append(
            f"This mesh contains node tag {_INT32_MAX}. PolyFEM's MshReader requires "
            f"node tags < {_INT32_MAX}. Renumber the nodes in Gmsh before solving.")
    return warnings


def cook(node):
    """Cook body of the internal Python SOP."""
    geo = node.geometry()
    asset = node.parent()

    path = asset.evalParm("File")
    if not path:
        return

    try:
        # Bind the digest to the bytes actually parsed, even on a network
        # share where the file may be replaced during the cook.
        with open(path, "rb") as source:
            data = source.read()
        digest = hashlib.sha256(data).hexdigest()
        mesh = _read_msh_data(data)
        del data
    except (OSError, MshParseError) as e:
        raise hou.NodeError(f"Failed to read MSH file: {e}")
    except Exception as e:  # a parser defect: still say which file
        raise hou.NodeError(
            f"Failed to read MSH file {path}: {type(e).__name__}: {e}")

    points = mesh["points"]
    n_points = len(points)
    if n_points == 0:
        raise hou.NodeError("MSH file contains no nodes")

    # msh_pt_id is consumed as Int32 by VEX and the PolyFEM HDA.
    tags = mesh["node_tags"]
    max_tag = int(tags.max())
    if max_tag > _INT32_MAX:
        raise hou.NodeError(
            f"MSH node tag {max_tag} exceeds Houdini msh_pt_id's signed Int32 "
            f"limit ({_INT32_MAX}); renumber the nodes in Gmsh.")

    cells = mesh["cells"]
    if not cells:
        raise hou.NodeError(
            f"MSH file contains {n_points} nodes but no elements: mesh the "
            "geometry in Gmsh (or save all elements) before exporting")

    # Entity convention from 2.2: polyfem ids must be positive, so if any
    # primary element has physical tag 0 (no physical group), shift ALL by +1.
    mesh_dim = max(FAMILY_DIM[f] for f in cells)
    compatibility_warnings = _polyfem_compatibility_warnings(cells, mesh_dim, max_tag)
    primary = tuple(f for f in PRIMARY_FAMILIES.get(mesh_dim, ()) if f in cells)
    if not primary:
        families = sorted(f for f in cells if FAMILY_DIM[f] == mesh_dim)
        raise hou.NodeError("\n".join([
            f"Unsupported primary element families in {mesh_dim}D mesh: {families}",
            *compatibility_warnings]))
    primary_entities = [cells[f]["entity"] for f in primary]
    shift = 1 if min(int(e.min()) for e in primary_entities) <= 0 else 0

    if shift and any(int(e.max()) == _INT32_MAX for e in primary_entities):
        raise hou.NodeError(
            f"Cannot shift Entity tags by +1: physical tag {_INT32_MAX} "
            "would overflow Houdini's signed Int32 Entity attribute.")

    low, high = points.min(axis=0), points.max(axis=0)
    if np.maximum(np.abs(low), np.abs(high)).max() > np.finfo(np.float32).max:
        raise hou.NodeError("MSH coordinates exceed Houdini's float32 position range. "
                            "Recenter or rescale the mesh in the source application.")
    _create_mesh_points(geo, points)
    geo.addAttrib(hou.attribType.Point, "msh_pt_id", -1, create_local_variable=False)
    geo.setPointIntAttribValuesFromString(
        "msh_pt_id", tags.astype(np.int32).tobytes(), int_type=hou.numericData.Int32)

    geo.addAttrib(
        hou.attribType.Global, "mesh_dim", -1, create_local_variable=False)
    geo.setGlobalAttribValue("mesh_dim", mesh_dim)

    def put(name, array, tuple_size):
        geo.addArrayAttrib(hou.attribType.Global, name, hou.attribData.Int, tuple_size)
        geo.setGlobalAttribValue(name, np.ascontiguousarray(array, dtype=np.int64).ravel().tolist())

    def put_strings(name, values):
        geo.addArrayAttrib(hou.attribType.Global, name, hou.attribData.String, 1)
        geo.setGlobalAttribValue(name, list(values))

    create_groups = (asset.parm("create_groups") is not None
                     and bool(asset.evalParm("create_groups")))
    import_surfaces = bool(asset.evalParm("import_surfaces"))
    all_names = mesh.get("physical_names", {})
    for name, text in (("msh_source_path", os.path.abspath(path)),
                       ("msh_source_sha256", digest)):
        geo.addAttrib(hou.attribType.Global, name, "", create_local_variable=False)
        geo.setGlobalAttribValue(name, text)
    geo.addAttrib(hou.attribType.Global, "msh_imported_surfaces", 0,
                  create_local_variable=False)
    geo.setGlobalAttribValue("msh_imported_surfaces", int(import_surfaces))

    boundary_families = {3: ("tri", "quad"), 2: ("line",)}.get(mesh_dim, ())
    boundaries = {}
    tagged_count = sum(int(np.count_nonzero(cells[name]["entity"]))
                       for name in boundary_families if name in cells)
    geo.addAttrib(hou.attribType.Global, "msh_source_boundary_count", 0,
                  create_local_variable=False)
    geo.setGlobalAttribValue("msh_source_boundary_count", tagged_count)
    if import_surfaces:
        for family in boundary_families:
            if family in cells:
                cell = cells[family]
                keep = cell["entity"] != 0
                if keep.any():
                    boundaries[family] = (cell["corners"][keep], cell["entity"][keep])

    group_notes = []
    if create_groups:
        prim_groups, notes = _group_names(
            "phys", mesh_dim, {int(t) for e in primary_entities for t in np.unique(e)},
            all_names)
        group_notes.extend(notes)
        surf_groups, notes = _group_names(
            "surf", mesh_dim - 1,
            {int(t) for _, e in boundaries.values() for t in np.unique(e)}, all_names)
        group_notes.extend(notes)

    used_points = np.zeros(n_points, dtype=bool)
    for family in primary:
        cell = cells[family]
        corners, entity = cell["corners"], cell["entity"]
        used_points[corners] = True
        put(f"{family}_conn", corners, 1)
        put(f"{family}_entity", entity + shift, 1)
        put(f"{family}_physical", entity, 1)
        if "order" in cell:
            put(f"{family}_order", cell["order"], 1)
        if create_groups:
            put_strings(f"{family}_group", [prim_groups[t] for t in entity.tolist()])

    names = {str(tag): name for (dim, tag), name in
             all_names.items() if dim == mesh_dim}
    geo.addAttrib(hou.attribType.Global, "msh_physical_names", "",
                  create_local_variable=False)
    geo.setGlobalAttribValue("msh_physical_names", json.dumps(names))

    surf_dim = mesh_dim - 1
    surf_names = {str(tag): name for (dim, tag), name in
                  all_names.items() if dim == surf_dim and surf_dim >= 1}
    geo.addAttrib(hou.attribType.Global, "msh_surface_physical_names", "",
                  create_local_variable=False)
    geo.setGlobalAttribValue("msh_surface_physical_names", json.dumps(surf_names))

    imported_surface_counts = {}
    for family, (corners, entity) in boundaries.items():
        used_points[corners] = True
        put(f"{family}_conn", corners, 1)
        put(f"{family}_entity", entity, 1)
        put(f"{family}_physical", entity, 1)
        imported_surface_counts[family] = len(entity)
        if create_groups:
            put_strings(f"{family}_group", [surf_groups[t] for t in entity.tolist()])

    n_loose = int((~used_points).sum())
    geo.addAttrib(hou.attribType.Global, "msh_loose_node_count", 0,
                  create_local_variable=False)
    geo.setGlobalAttribValue("msh_loose_node_count", n_loose)
    if n_loose > 0:
        geo.addAttrib(hou.attribType.Point, "__msh_loose", 0,
                      create_local_variable=False)
        geo.setPointIntAttribValuesFromString(
            "__msh_loose",
            np.ascontiguousarray((~used_points).astype(np.int32)).tobytes(),
            int_type=hou.numericData.Int32)

    quality = {}
    n_inverted_tets, n_roundoff_damage = _primary_quality(points, cells, primary, quality)
    for kind, indices in quality.items():
        put("__msh_" + kind, indices, 1)
    n_invalid = len(quality.get("invalid", ()))
    n_invalid_hexes = n_invalid - n_inverted_tets
    n_uncertain = len(quality.get("uncertain", ()))
    for name, value in (("msh_invalid_cell_count", n_invalid),
                        ("msh_uncertain_hex_count", n_uncertain),
                        ("msh_precision_loss_count", n_roundoff_damage)):
        geo.addAttrib(hou.attribType.Global, name, 0, create_local_variable=False)
        geo.setGlobalAttribValue(name, int(value))
    roundoff_warning = (
        f"{n_roundoff_damage:,} element(s) valid in the float64 MSH collapse or "
        "invert in Houdini's float32 P. The Direct SOP path sends these rounded "
        "coordinates to the solver. Inspect msh_precision_loss. "
        "Recenter the mesh near the origin before import."
    ) if n_roundoff_damage else ""

    supported = set(primary)
    if mesh_dim == 3:
        supported.update(("tri", "quad", "line", "point"))
    elif mesh_dim == 2:
        supported.update(("line", "point"))
    elif mesh_dim == 1:
        supported.add("point")
    warnings = compatibility_warnings.copy()
    unsupported = sorted(set(cells) - supported)
    if unsupported:
        counts = ", ".join(f"{len(cells[f]['entity'])} {f}"
                           for f in unsupported)
        warnings.append(
            f"Ignored elements this reader does not load: {counts} (only "
            f"{'/'.join(primary)} are loaded as {mesh_dim}D elements), so "
            "part of the mesh is missing.")

    # Elements in more than one physical group. PolyFEM assigns each element
    # one group, the first; MSH 2.2 also writes such an element once per
    # group, and those copies were left out above.
    shown_dims = {mesh_dim}
    if mesh_dim in (2, 3) and import_surfaces:
        shown_dims.add(mesh_dim - 1)

    def label(dim, tag):
        name = all_names.get((dim, tag))
        return f'{tag} "{name}"' if name else str(tag)

    for dim, tags in mesh.get("shared_groups", ()):
        if dim not in shown_dims:
            continue
        others = ", ".join(label(dim, t) for t in tags[1:])
        warnings.append(
            f"Physical groups {', '.join(label(dim, t) for t in tags)} "
            f"share elements; each is loaded in its first group, "
            f"{label(dim, tags[0])}, as PolyFEM assigns it, so {others} "
            "get none of them.")
    duplicates = int(mesh.get("duplicate_elements", {}).get(mesh_dim, 0))
    geo.addAttrib(hou.attribType.Global, "msh_duplicate_elements", 0,
                  create_local_variable=False)
    geo.setGlobalAttribValue("msh_duplicate_elements", duplicates)

    # Human-readable mesh summary for the Mesh Summary readout.
    elem_parts = [f"{len(cells[f]['entity']):,} {f}" for f in primary]
    prim_tags = sorted({int(t) for f in primary for t in np.unique(cells[f]["entity"])})
    group_labels = [
        f"{t}:{all_names[(mesh_dim, t)]}" if (mesh_dim, t) in all_names else str(t)
        for t in prim_tags[:8]]
    if len(prim_tags) > 8:
        group_labels.append(f"+{len(prim_tags) - 8} more")
    version_txt = mesh.get("version", "?")
    summary_lines = [
        f"MSH {version_txt} | {mesh_dim}D | {n_points:,} nodes | "
        + ", ".join(elem_parts),
        "Size (X × Y × Z, file units)  " + " × ".join(f"{v:.6g}" for v in high - low),
        f"Physical groups ({len(prim_tags)}): " + ", ".join(group_labels),
    ]
    flags = []
    if asset.evalParm("inspect_shape"):
        if mesh_dim == 3:
            flags.append(_put_shape_metrics(geo, cells, primary, points))
        else:
            flags.append("Shape inspection applies to tetrahedra and hexahedra.")
    if imported_surface_counts:
        flags.append(
            "imported boundaries: "
            + ", ".join(f"{c:,} {f}" for f, c in imported_surface_counts.items()))
    elif surf_names:
        flags.append(f"{len(surf_names)} named boundary group(s) available")
    if n_loose:
        flags.append(f"{n_loose:,} loose/higher-order nodes (group: msh_loose_nodes)")
    if n_inverted_tets:
        flags.append(f"WARNING: {n_inverted_tets:,} inverted/zero-volume tets")
    if n_invalid_hexes:
        flags.append(f"WARNING: {n_invalid_hexes:,} hexes with a nonpositive Jacobian")
    if n_invalid:
        flags.append("Inspect primitive group msh_invalid_cells")
    if n_uncertain:
        flags.append(f"{n_uncertain:,} hexes need review (msh_uncertain_hexes)")
    if duplicates:
        flags.append(f"WARNING: {duplicates:,} duplicate MSH 2.2 elements")
    summary_lines.extend(flags)
    summary_lines.extend(group_notes)
    summary_lines.extend("WARNING: " + warning for warning in compatibility_warnings)
    if roundoff_warning:
        summary_lines.append("WARNING: " + roundoff_warning)
        warnings.append(roundoff_warning)
    geo.addAttrib(hou.attribType.Global, "msh_summary", "",
                  create_local_variable=False)
    geo.setGlobalAttribValue("msh_summary", "\n".join(summary_lines))

    if duplicates:
        warnings.append(
            f"This MSH 2.2 file writes {duplicates} elements twice or more "
            "(once per physical group they are in); each is loaded once. "
            "PolyFEM reads every copy and stops ('the same element'), so the "
            "PolyFEM node refuses this mesh: save it from Gmsh as MSH 4.1 "
            "(each element once, in its first group), or put each element "
            "in a single physical group.")
    if warnings:
        raise hou.NodeWarning("\n".join(warnings))


def reload(kwargs):
    node = kwargs["node"]
    inner = node.node("read_msh")
    if inner is not None:
        try:
            inner.cook(force=True)
        except hou.OperationFailed:
            # The Python SOP already holds the parser's actionable error.
            # Keep it on the node without a second callback traceback.
            if hou.isUIAvailable():
                hou.ui.setStatusMessage(_load_error(inner), hou.severityType.Error)
            return False
        return True
    return False
