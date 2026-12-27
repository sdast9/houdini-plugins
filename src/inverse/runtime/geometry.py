"""Reference P1 geometry, exact regional quadrature, and point registration."""
def ib_grid(n, dim, size=1.):
    n = int(n)
    ib_require(1 <= n <= (200 if dim == 2 else 45), "Use 1–200 divisions in 2D or 1–45 in 3D.")
    coords = np.indices((n + 1,) * dim).reshape(dim, -1).T
    p = np.zeros((len(coords), 3))
    p[:, :dim] = coords * (float(size)/n)
    starts = np.flatnonzero((coords < n).all(axis=1))
    stride = (n + 1) ** np.arange(dim - 1, -1, -1)
    offsets = [[0, *np.cumsum(stride[list(order)])] for order in itertools.permutations(range(dim))]
    c = (starts[:, None, None] + np.array(offsets)).reshape(-1, dim + 1)
    return dict(points=p, cells=c, bodies=np.ones(len(c), dtype=int))


def ib_normals(points, facets, dim):
    f = points[facets]
    e = f[:, 1] - f[:, 0]
    if dim == 3:
        return np.cross(e, f[:, 2] - f[:, 0]) * .5
    return np.column_stack((e[:, 1], -e[:, 0], np.zeros(len(e))))


def ib_face_keys(rows):
    a = np.ascontiguousarray(np.sort(rows, axis=1), dtype=np.int64)
    return a.view(np.dtype((np.void, a.shape[1] * a.itemsize))).ravel()


def ib_facet_components(faces, count, per_cell, *, closed=False):
    """Return labels of elements joined by full facets, checking consistent orientation."""
    _, idx, inverse, counts = np.unique(ib_face_keys(faces), return_index=True,
                                        return_inverse=True, return_counts=True)
    if closed:
        ib_require(np.all(counts == 2), "Enclosed volume needs an entire closed, watertight surface.")
    ib_require(max(counts) <= 2, "Non-manifold mesh. Repair facets shared by three or more cells.")
    first = idx[inverse.ravel()]
    second = np.flatnonzero(first != np.arange(len(faces)))
    first = first[second]
    if faces.shape[1] > 1:
        parity = faces[:, 0] > faces[:, 1]
        if faces.shape[1] == 3:
            parity ^= (faces[:, 0] > faces[:, 2]) ^ (faces[:, 1] > faces[:, 2])
        ib_require(np.all(parity[first] != parity[second]),
                   "Adjacent elements overlap or fold across a shared facet. Repair the reference mesh.")
    parent = np.arange(count)
    a, b = first//per_cell, second//per_cell
    while len(a):
        high = np.maximum(a, b)
        np.minimum.at(parent, high, np.minimum(a, b))
        while np.any(parent != parent[parent]):
            parent = parent[parent]
        a, b = parent[a], parent[b]
        active = a != b
        a, b = a[active], b[active]
    return np.sort(idx[counts == 1]), parent


class IBMesh:
    def __init__(self, arrays, regions=(), thickness=1.):
        x = self.x = np.asarray(arrays["points"], dtype=np.float64)
        c = self.c = np.array(arrays["cells"], dtype=np.int64, copy=True)
        ib_require(x.ndim == 2 and x.shape[1] == 3 and len(x) and np.isfinite(x).all(),
                   "Expected finite XYZ mesh coordinates.")
        ib_require(c.ndim == 2 and len(c) and c.shape[1] in (3, 4)
                   and c.min() >= 0 and c.max() < len(x), "Use linear triangle or tetrahedral cells.")
        self.n = len(x)
        self.arrays = arrays
        if "parent_edges" in arrays:
            original = len(x)-len(arrays["parent_edges"])
            self.parents = {original+i: pair for i,pair in enumerate(arrays["parent_edges"])}
        self.d = d = c.shape[1] - 1
        self.thickness = thickness if d == 2 else 1.
        ib_require(d == 3 or not np.any(x[:, 2]), "For a planar model, place all points at Z = 0.")
        ib_require(np.bincount(c.ravel(), minlength=len(x)).all(), "Remove unused nodes.")
        ib_require(len(np.unique(x, axis=0)) == len(x),
                   "Coincident mesh nodes cannot be matched uniquely to the solver. Weld or separate them.")
        ib_require(len(np.unique(ib_face_keys(c))) == len(c), "Remove duplicate elements.")
        self.span = np.ptp(x, axis=0)
        self.tol = self.span.max()*1.e-9
        ib_require(np.all(self.span[:d] > 0), "The mesh is flat in a required direction.")
        edges = x[c[:, 1:], :d] - x[c[:, :1], :d]
        det = np.linalg.det(edges)
        ib_require(np.isfinite(det).all() and np.all(abs(det) >
                   1e-12*np.linalg.norm(edges, axis=(1, 2))**d), "Degenerate or very thin element.")
        flip = det < 0
        c[flip, :2] = c[flip, :2][:, ::-1]
        self.inverses = np.linalg.inv(x[c[:, 1:], :d]-x[c[:, :1], :d])
        self.vol = abs(det) / math.factorial(d) * self.thickness
        self.body = np.array(arrays.get("bodies", np.ones(len(c))), dtype=np.int64)
        ib_require(self.body.shape == (len(c),), "One material tag per cell is required.")
        self.centers = x[c].mean(axis=1)
        pattern = ((0, 1), (1, 2), (2, 0)) if d == 2 else (
            (0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3))
        faces = c[:, np.array(pattern)].reshape(-1, d)
        idx, labels = ib_facet_components(faces, len(c), d+1)
        self.components = np.empty(len(x), dtype=int)
        self.components[c] = c[labels, :1]
        ib_require(np.all(self.components[c] == c[labels, :1]),
                   "Solid components touch only at a node or edge. Join full facets or separate the meshes.")
        self.facets = faces[idx]
        self.owner = idx // (d+1)
        self.normals = ib_normals(x, self.facets, d) * self.thickness
        self.area = np.linalg.norm(self.normals, axis=1)
        self.mid = x[self.facets].mean(axis=1)
        self.groups = np.full(len(idx), -1, dtype=np.int64)
        if "skin" in arrays:
            skin = arrays["skin"]
            ib_require(skin.ndim == 2 and skin.shape[1] == d and len(skin) == len(arrays["tags"]),
                       "Boundary file has the wrong face size.")
            keys = ib_face_keys(skin)
            ib_require(len(np.unique(keys)) == len(skin), "Repeated boundary facets. Assign each face once.")
            _, i, j = np.intersect1d(ib_face_keys(self.facets), keys, return_indices=True)
            self.groups[i] = arrays["tags"][j]
            if "strict_skin" in arrays:
                ib_require(len(i) == len(skin), "Sideset file contains a non-exterior or unrecognized facet.")
            if "parent_edges" in arrays:
                ib_require(len(i) == len(self.facets), "Missing boundary facets after subdivision.")
                self.parent_facets = np.empty(len(i), dtype=int)
                self.parent_facets[i] = j//(2**(d-1))
        self.regions = {}
        for r in regions:
            key = ib_name(r["name"], "Region").lower()
            lo, hi = ib_vector(r["min"], "Region min"), ib_vector(r["max"], "Region max")
            ib_require(key not in self.regions and np.all(lo <= hi), f"Duplicated or inverted region {key}.")
            self.regions[key] = (lo, hi)
        self.selected = {}
        self.index = None

    def select(self, label, boundary=False):
        key = str(label).strip().lower()
        cache = (key, boundary)
        if cache in self.selected:
            return self.selected[cache]
        centers = self.mid if boundary else self.centers
        head, _, suffix = key.partition(":")
        if key in ("all", "skin"):
            ib_require(boundary or key == "all", "Use all for a whole-volume observation.")
            mask = np.ones(len(centers), dtype=bool)
        elif head == "body" and suffix.lstrip("-").isdigit():
            mask = (self.body[self.owner] if boundary else self.body) == int(suffix)
        elif head == "box" and suffix in self.regions:
            lo, hi = self.regions[suffix]
            mask = np.all((centers >= lo-self.tol) & (centers <= hi+self.tol), axis=1)
        elif head == "group" and suffix:
            name = ("nodes_" if boundary else "cells_") + suffix
            if name not in self.arrays and boundary and "cells_"+suffix in self.arrays:
                mask = self.arrays["cells_"+suffix][self.owner].astype(bool)
            else:
                ib_require(name in self.arrays, f"Missing mesh group {suffix} for {key}.")
                vals = self.arrays[name].astype(bool)
                mask = vals[self.facets].all(axis=1) if boundary else vals
        elif boundary and head in ("tag", "surface") and suffix.lstrip("-").isdigit():
            mask = self.groups == int(suffix)
        elif boundary and key in ("xmin", "ymin", "zmin", "xmax", "ymax", "zmax"):
            a = "xyz".index(key[0])
            ib_require(a < self.d, "A planar model has no Z face.")
            extreme = (np.min if key.endswith("min") else np.max)(self.x[:, a])
            mask = np.all(abs(self.x[self.facets, a] - extreme) <= self.tol, axis=1)
        else:
            raise IBInputError(f"Unknown {'surface' if boundary else 'solid'} region {label!r}. "
                               "Check the name and region type.")
        ids = np.flatnonzero(mask)
        ib_require(len(ids), f"Region {label!r} is empty. Check coordinates, surface IDs or group membership.")
        self.selected[cache] = ids
        return ids

    def gradients(self, u):
        # Form I + grad(u) to avoid losing small motion on translated meshes.
        d = self.d
        edges = u[self.c[:, 1:], :d]-u[self.c[:, :1], :d]
        f = np.broadcast_to(np.eye(3), (len(self.c), 3, 3)).copy()
        f[:, :d, :d] += np.swapaxes(self.inverses @ edges, 1, 2)
        return f

    def _tree(self):
        verts = self.x[self.c]
        low, high = verts.min(axis=1), verts.max(axis=1)

        def split(ids):
            lo, hi = low[ids].min(axis=0), high[ids].max(axis=0)
            if len(ids) <= 24:
                return lo, hi, ids, ()
            ax = np.argmax(hi-lo)
            m = len(ids)//2
            ii = ids[np.argpartition(self.centers[ids, ax], m)]
            return lo, hi, None, (split(ii[:m]), split(ii[m:]))
        return split(np.arange(len(self.c)))

    def locate(self, locations):
        """Find all incident elements for a reference sample. Never snap across tissue or a gap."""
        if self.index is None:
            self.index = self._tree()
        p = np.asarray(locations, dtype=np.float64)
        hits = [[] for _ in p]
        stack = [(self.index, np.arange(len(p)))]
        while stack:
            (lo, hi, ids, kids), ix = stack.pop()
            ix = ix[((p[ix] >= lo-self.tol) & (p[ix] <= hi+self.tol)).all(axis=1)]
            if not len(ix):
                continue
            if kids:
                stack.extend((kid, ix) for kid in kids)
                continue
            for start in range(0, len(ix), 2048):
                batch = ix[start:start+2048]
                diff = p[batch, None, :self.d] - self.x[self.c[ids, 0], :self.d]
                b = np.einsum("nki,kij->nkj", diff, self.inverses[ids])
                weights = np.concatenate((1-b.sum(axis=2, keepdims=True), b), axis=2)
                for i, j in zip(*np.nonzero(np.min(weights, axis=2) >= -1e-8)):
                    hits[batch[i]].append((int(ids[j]), weights[i, j]))
        for pos, row in zip(p, hits):
            ib_require(row, f"Tracking location {pos.tolist()} is outside the reference mesh. "
                            "Check coordinate registration, pixel calibration and units.")
            row.sort(key=lambda v: v[0])
            if len(row) > 1:
                vertices = [set(self.c[k][b > 1e-7]) for k, b in row]
                ib_require(all(s == vertices[0] for s in vertices),
                           f"Overlapping cells give ambiguous tracking at {pos.tolist()}.")
        return hits

    def write(self, folder, tags):
        d = self.d
        with (folder/"domain.msh").open("w", encoding="ascii", newline="\n") as f:
            f.write(f"$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$Nodes\n{self.n}\n")
            np.savetxt(f, np.c_[np.arange(1, self.n+1), self.x], fmt="%d %.17g %.17g %.17g")
            f.write(f"$EndNodes\n$Elements\n{len(self.c)}\n")
            np.savetxt(f, np.c_[np.arange(1, len(self.c)+1), self.c+1],
                       fmt=f"%d {2 if d==2 else 4} 2 1 1" + " %d"*(d+1))
            f.write("$EndElements\n")
        np.savetxt(folder/"volumes.txt", tags, fmt="%d")


def ib_tube(sectors=12, layers=1, rings=2, inner=4., outer=5., length=12.):
    """A conforming, open-ended cylindrical wall. The angular seam shares nodes."""
    sectors, layers, rings = int(sectors), int(layers), int(rings)
    ib_require(6 <= sectors <= 256 and 1 <= layers <= 24 and 1 <= rings <= 96,
               "Check the number of tube sectors, layers and axial divisions.")
    ib_require(0 < inner < outer and length > 0, "Use positive tube dimensions and an outer radius larger than the bore.")
    ijk = np.indices((layers+1, sectors, rings+1)).reshape(3, -1).T
    r = inner + (outer-inner)*ijk[:, 0]/layers
    angle = ijk[:, 1]*(2*math.pi/sectors)
    ca, sa = np.cos(angle), np.sin(angle)
    ca[abs(ca)<1e-14] = 0
    sa[abs(sa)<1e-14] = 0
    points = np.c_[r*ca, r*sa, length*ijk[:, 2]/rings]
    steps = np.array([np.vstack((np.zeros(3, dtype=int), np.cumsum(np.eye(3, dtype=int)[list(p)], axis=0)))
                      for p in itertools.permutations(range(3))])
    origins = ijk[(ijk[:, 0] < layers) & (ijk[:, 2] < rings)]
    vertices = origins[:, None, None, :] + steps[None, :, :, :]
    cells = ((vertices[..., 0]*sectors + vertices[..., 1] % sectors)*(rings+1)+vertices[..., 2]).reshape(-1, 4)
    arrays = dict(points=points, cells=cells, bodies=ijk[cells, 0].min(axis=1)+1)
    faces = IBMesh(arrays).facets
    tags = np.zeros(len(faces), dtype=int)
    tags[(ijk[faces, 0] == 0).all(axis=1)] = 10
    tags[(ijk[faces, 0] == layers).all(axis=1)] = 20
    tags[(ijk[faces, 2] == 0).all(axis=1)] = 30
    tags[(ijk[faces, 2] == rings).all(axis=1)] = 40
    ib_require(tags.all(), "Unexpected exterior facets in tube geometry.")
    arrays.update(skin=faces, tags=tags)
    return arrays


def ib_refine(mesh):
    """Conforming midpoint subdivision. Keep original point numbers, face IDs and cell attributes."""
    edges = np.array(list(itertools.combinations(range(mesh.d+1), 2)))
    ordered, inv = np.unique(np.sort(mesh.c[:, edges].reshape(-1, 2), axis=1),
                             axis=0, return_inverse=True)
    midpoints = inv.reshape(len(mesh.c), -1)+mesh.n
    nodes = np.c_[mesh.c, midpoints]
    # Tetrahedral central octahedron has diagonal 01--23.
    pattern = np.array([[0, 3, 4], [1, 3, 5], [2, 4, 5], [3, 4, 5]]) if mesh.d == 2 else np.array([
        [0, 4, 5, 6], [1, 4, 7, 8], [2, 5, 7, 9], [3, 6, 8, 9],
        [4, 9, 5, 6], [4, 9, 6, 8], [4, 9, 8, 7], [4, 9, 7, 5]])
    arrays = dict(points=np.vstack((mesh.x, mesh.x[ordered].mean(axis=1))), parent_edges=ordered,
                  cells=nodes[:, pattern].reshape(-1, mesh.d+1),
                  bodies=np.repeat(mesh.body, len(pattern)))
    for k, vals in mesh.arrays.items():
        if k.startswith(("cells_", "fiber_")):
            arrays[k] = np.repeat(vals, len(pattern), axis=0)
        elif k.startswith("nodes_"):
            arrays[k] = np.r_[vals, np.all(vals[ordered], axis=1)]
    skin = mesh.facets
    edge_map = {tuple(e): i+mesh.n for i, e in enumerate(ordered)}
    boundary = np.array(list(itertools.combinations(range(mesh.d), 2)))
    faces = np.c_[skin, np.array([[edge_map[tuple(sorted(pair))] for pair in face] for face in skin[:, boundary]])]
    split = np.array([[0, 2], [1, 2]]) if mesh.d == 2 else np.array(
        [[0, 3, 4], [1, 3, 5], [2, 4, 5], [3, 4, 5]])
    arrays.update(skin=faces[:, split].reshape(-1, mesh.d), tags=np.repeat(mesh.groups, len(split)),
                  strict_skin=np.array([1]))
    return arrays


def ib_pad(n, size):
    """A square tissue pad half as thick as it is wide, graded toward the top center."""
    ib_require(4 <= n <= 48 and n % 2 == 0, "Choose an even number of pad divisions from 4 to 48.")
    half = n//2
    ijk = np.indices((n+1, n+1, half+1)).reshape(3, -1).T
    x = ijk/half - 1.
    points = size*.5*(1. + np.sinh(1.8*x)/np.sinh(1.8))
    starts = np.flatnonzero((ijk < [n, n, half]).all(1))
    # Alternate complementary five-tet patterns for conforming, mirror-symmetric faces.
    flip = (ijk[starts].sum(1)+half+1) % 2
    stride = np.array([(n+1)*(half+1), half+1, 1])
    corners = np.indices((2, 2, 2)).reshape(3, -1).T
    seed = np.array([[0, 3, 5, 6], [1, 0, 3, 5], [2, 0, 3, 6], [4, 0, 5, 6], [7, 3, 5, 6]])
    local = (corners @ stride)[np.where(flip[:, None, None], 7-seed, seed)]
    cells = (starts[:, None, None]+local).reshape(-1, 4)
    return dict(points=points, cells=cells, bodies=np.ones(len(cells), dtype=int))
