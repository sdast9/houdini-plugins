"""One homogeneous, first-order domain. Preview indices equal the written MSH indices."""
import itertools
import math
from pathlib import Path

import hou
import numpy as np

# Outward local facets for positively oriented elements. The optional
# strips along 2D edges are drawn only by the boundary preview.
_FACETS = {
    "tri": ((0, 1), (1, 2), (2, 0)),
    "quad": ((0, 1), (1, 2), (2, 3), (3, 0)),
    "tet": ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)),
    "hex": ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
            (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)),
}
_GMSH_ID = {"tri": 2, "quad": 3, "tet": 4, "hex": 5}
_BOUNDARY_KIND = {"tri": "line", "quad": "line", "tet": "tri", "hex": "quad"}


def _example_mesh(dim, n):
    """Split all grid cells along consistent diagonals, including shared faces."""
    if not 2 <= n <= (120 if dim == 2 else 24):
        raise hou.NodeError("Use 2–120 divisions in 2D or 2–24 in 3D.")
    coords = np.indices((n + 1,) * dim).reshape(dim, -1).T
    points = np.zeros((len(coords), 3))
    points[:, :dim] = coords / n
    starts = np.flatnonzero((coords < n).all(axis=1))
    stride = (n + 1) ** np.arange(dim - 1, -1, -1)
    offsets = [[0, *np.cumsum(stride[list(order)])]
               for order in itertools.permutations(range(dim))]
    cells = (starts[:, None, None] + np.array(offsets)).reshape(-1, dim + 1)
    return points, "tri" if dim == 2 else "tet", cells


def _file_domain(path):
    if not path.strip() or not os.path.isfile(path):
        raise hou.NodeError("Choose an existing Gmsh .msh file on the Mesh tab.")
    mesh = read_msh(path)
    blocks = mesh["cells"]
    if any(k in blocks for k in ("prism", "pyramid")):
        raise hou.NodeError("Prisms and pyramids are not supported. Supply one linear cell family.")
    primary = [k for k in ("tet", "hex") if k in blocks] or [
        k for k in ("tri", "quad") if k in blocks]
    if len(primary) != 1:
        raise hou.NodeError("Use one cell family per domain (triangles, quads, tets or hexes).")
    kind = primary[0]
    block = blocks[kind]
    if block["gmsh_types"] != [_GMSH_ID[kind]]:
        raise hou.NodeError("Supply linear mesh elements. Set higher solution order on the Physics tab.")
    boundary_dim = 1 if kind in ("tri", "quad") else 2
    if any(dim == boundary_dim for dim, _ in mesh["shared_groups"]):
        raise hou.NodeError("A boundary belongs to multiple physical groups. Export disjoint groups.")
    return mesh["points"], kind, block["corners"].copy(), blocks.get(_BOUNDARY_KIND[kind]), \
        mesh["physical_names"]


def _sop_domain(node):
    path = node.evalParm("source_sop").strip()
    sop = node.node(path) if path else None
    if sop is None or sop.type().category() != hou.sopNodeTypeCategory():
        raise hou.NodeError("Choose an existing Source SOP in a separate geometry object.")
    if sop.path().startswith(node.path() + "/"):
        raise hou.NodeError("Choose a Source SOP outside this node to avoid a cook loop.")
    geo = sop.geometry()
    if geo is None or sop.errors():
        raise hou.NodeError(f"Source SOP {path} failed to cook. " + " ".join(sop.errors()))
    points = np.frombuffer(geo.pointFloatAttribValuesAsString(
        "P", float_type=hou.numericData.Float64), dtype=np.float64).reshape(-1, 3)
    bulk = _bulk_sop_vertices(geo, {hou.primType.Tetrahedron: (4, 4),
                                    hou.primType.Hexahedron: (5, 8)})
    if bulk is not None:
        element_type, vertices = bulk
        return points, "tet" if element_type == 4 else "hex", vertices, geo
    blocks = {"tet": [], "hex": [], "tri": [], "quad": []}
    skin = []
    for prim in geo.iterPrims():
        ids = [v.point().number() for v in prim.vertices()]
        if prim.type() == hou.primType.Tetrahedron:
            blocks["tet"].append(ids)
        elif prim.type() == hou.primType.Hexahedron:
            blocks["hex"].append([ids[i] for i in (0, 1, 3, 2, 4, 5, 7, 6)])
        elif prim.type() == hou.primType.Polygon and prim.isClosed() and len(ids) in (3, 4):
            blocks["tri" if len(ids) == 3 else "quad"].append(ids)
            skin.append((tuple(sorted(ids)), prim.number()))
        else:
            raise hou.NodeError(f"Unsupported primitive {prim.number()}. Isolate the simulation cells.")
    primary = [k for k in ("tet", "hex") if blocks[k]]
    if primary:
        _check_sop_skin(skin, {4: blocks["tet"], 5: blocks["hex"]})
    else:
        primary = [k for k in ("tri", "quad") if blocks[k]]
    if len(primary) != 1:
        raise hou.NodeError("Use a nonempty SOP with one cell family, e.g. a Tet Conform output.")
    return points, primary[0], np.array(blocks[primary[0]], dtype=np.int64), geo


def _row_keys(indices):
    a = np.ascontiguousarray(np.sort(indices, axis=1), dtype=np.int64)
    return a.view(np.dtype((np.void, a.shape[1] * a.itemsize))).ravel()


def _exterior(kind, elements):
    pattern = np.asarray(_FACETS[kind])
    faces = elements[:, pattern].reshape(-1, pattern.shape[1])
    _, first, counts = np.unique(_row_keys(faces), return_index=True, return_counts=True)
    if np.any(counts > 2):
        raise hou.NodeError("Non-manifold domain. An edge (2D) or face (3D) has more than two cells.")
    exterior = faces[np.sort(first[counts == 1])]
    if not len(exterior):
        raise hou.NodeError("No exterior facets found. Check for duplicate cells.")
    return exterior


def _orient(points, kind, cells):
    if not len(cells) or not np.isfinite(points).all():
        raise hou.NodeError("A nonempty mesh with finite coordinates is required.")
    used = np.bincount(cells.ravel(), minlength=len(points))
    if not used.all():
        raise hou.NodeError("Remove unused points before solving. Every point must belong to a cell.")
    if kind in ("tet", "hex"):
        # Share the solid pipeline's orientation and trilinear hex checks.
        _, flipped, uncertain = _orient_sop_cells(
            points, cells, range(len(cells)), _GMSH_ID[kind], True)
        return flipped, uncertain
    if len(np.unique(_row_keys(cells))) != len(cells):
        raise hou.NodeError("Duplicate elements. Check for overlapping copies of the mesh.")
    if np.any(points[:, 2] != 0):
        raise hou.NodeError("2D cells must lie in XY at Z = 0. For a 3D solid use Tet Conform or Tet Embed.")
    xy = points[cells, :2]
    edges = np.roll(xy, -1, axis=1) - xy
    after = np.roll(edges, -1, axis=1)
    det = edges[:, :, 0]*after[:, :, 1] - edges[:, :, 1]*after[:, :, 0]
    flip = [0, 2, 1] if kind == "tri" else [0, 3, 2, 1]
    reverse = (det < 0).all(axis=1)
    bad = np.flatnonzero(~np.isfinite(det).all(axis=1) | ~(reverse | (det > 0).all(axis=1)))
    if len(bad):
        raise hou.NodeError(f"Degenerate or folded {kind} element {bad[0]}. Repair the mesh before solving.")
    cells[reverse] = cells[reverse][:, flip]
    return int(reverse.sum()), 0


def domain(node):
    source = node.evalParm("mesh_source")
    if source == "demo":
        source = "square" if node.evalParm("simulation") in ("stokes", "navier") else "cube"
    block = geo = None
    names = {}
    if source == "msh":
        points, kind, cells, block, names = _file_domain(node.evalParm("msh_file"))
    elif source == "sop":
        points, kind, cells, geo = _sop_domain(node)
    elif source in ("square", "cube"):
        points, kind, cells = _example_mesh(2 if source == "square" else 3, node.evalParm("divisions"))
    else:
        raise hou.NodeError("Choose a mesh source.")
    flipped, uncertain = _orient(points, kind, cells)
    facets = _exterior(kind, cells)
    dim = 2 if kind in ("tri", "quad") else 3
    groups = np.full(len(facets), -1, dtype=np.int64)
    if block is not None:
        keys = _row_keys(block["corners"])
        common, f, b = np.intersect1d(_row_keys(facets), keys, return_indices=True)
        groups[f] = block["entity"][b]
    return dict(points=points, cells=cells, kind=kind, dim=dim, facets=facets,
                groups=groups, names=names, geo=geo, flipped=flipped, uncertain=uncertain)


def write_domain(mesh, directory, ids, filename="domain.msh"):
    """Use one dense ordering for all sources, including sparse Gmsh node tags."""
    points, cells = mesh["points"], mesh["cells"]
    with (directory / filename).open("w", encoding="ascii", newline="\n") as handle:
        handle.write(f"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{len(points)}\n")
        np.savetxt(handle, np.column_stack((np.arange(1, len(points)+1), points)),
                   fmt="%d %.17g %.17g %.17g")
        handle.write(f"$EndNodes\n$Elements\n{len(cells)}\n")
        rows = np.column_stack((np.arange(1, len(cells)+1), cells + 1))
        np.savetxt(handle, rows, fmt=f"%d {_GMSH_ID[mesh['kind']]} 2 1 1" + " %d" * cells.shape[1])
        handle.write("$EndElements\n")
    if filename != "domain.msh":
        return
    assigned = ids > 0
    np.savetxt(directory / "sidesets.txt",
               np.column_stack((ids[assigned], mesh["facets"][assigned])), fmt="%d")
