"""Quasistatic, frictionless contact with a prescribed, faceted spherical probe."""
def ib_probe_sphere(n):
    """Closed symmetric octahedral subdivision, including both exact axial poles."""
    table, faces = {}, []
    for x, y, z in itertools.product((-1, 1), repeat=3):
        def vertex(i, j):
            return table.setdefault((x*i, y*j, z*(n-i-j)), len(table))

        for i in range(n):
            for j in range(n-i):
                a, b, c = vertex(i, j), vertex(i+1, j), vertex(i, j+1)
                faces.append((a, b, c) if x*y*z > 0 else (a, c, b))
                if i+j+1 < n:
                    d = vertex(i+1, j+1)
                    faces.append((d, c, b) if x*y*z > 0 else (d, b, c))
    p = np.sin(np.asarray(list(table), dtype=float)*(np.pi*.5/n))
    return ib_unit(p, "sphere vertex"), np.asarray(faces, dtype=int)


def ib_dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def ib_nearest_tri(p, tri):
    """Nearest point on each closed triangle, including edge and vertex minima."""
    a, b, c = np.moveaxis(tri, -2, 0)
    ab, ac, ap = b-a, c-a, p-a
    normal = np.cross(ab, ac)
    norm2 = ib_dot(normal, normal)
    if np.any(norm2 <= 0):
        raise IBSolveError("Degenerate surface triangle at the probe.")
    v = ib_dot(np.cross(ap, ac), normal)
    w = ib_dot(np.cross(ab, ap), normal)
    inside = (v >= 0) & (w >= 0) & (v+w <= norm2)
    nearest = p - (ib_dot(ap, normal)/norm2)[..., None]*normal
    squared = np.where(inside, ib_dot(p-nearest, p-nearest), np.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end-start
        t = np.clip(ib_dot(p-start, edge)/ib_dot(edge, edge), 0., 1.)
        q = start + t[..., None]*edge
        d2 = ib_dot(p-q, p-q)
        nearest = np.where((d2 < squared)[..., None], q, nearest)
        squared = np.minimum(squared, d2)
    return nearest


def ib_separation(a, b):
    """Euclidean gap of paired disjoint triangles. Check all VF and interior EE minima."""
    best = np.inf
    for p, tri in ((a, b), (b, a)):
        delta = p - ib_nearest_tri(p, tri[:, None])
        best = min(best, ib_dot(delta, delta).min())
    edge_a = (np.roll(a, -1, axis=1)-a)[:, :, None]
    edge_b = (np.roll(b, -1, axis=1)-b)[:, None]
    cross = np.cross(edge_a, edge_b)
    h = ib_dot(cross, cross)
    diff = b[:, None]-a[:, :, None]
    s = ib_dot(np.cross(diff, edge_b), cross)
    t = ib_dot(np.cross(diff, edge_a), cross)
    valid = (h > 0) & (s > 0) & (s < h) & (t > 0) & (t < h)
    if valid.any():
        best = min(best, (ib_dot(diff, cross)[valid]**2 / h[valid]).min())
    return math.sqrt(best)


def ib_intersects_probe(triangle, normals, heights):
    """Clip a triangle against the closed convex probe. Only needed within the faceting error."""
    signs = normals @ triangle.T - heights[:, None]
    if (signs.min(axis=1) > 0.).any():
        return False
    polygon = list(triangle)
    for index in np.flatnonzero(signs.max(axis=1) > 0.):
        n, h = normals[index], heights[index]
        clipped, p = [], polygon[-1]
        a = n @ p - h
        for q in polygon:
            b = n @ q - h
            if (a <= 0.) != (b <= 0.):
                clipped.append(p + (a/(a-b))*(q-p))
            if b <= 0.:
                clipped.append(q)
            p, a = q, b
        if not clipped:
            return False
        polygon = clipped
    return True


def ib_probe_gap(skin, probe, center):
    """Find closest surface features independently of PolyFEM's contact output."""
    # A nearest point q to the center puts its entire triangle in the half-space
    # x dot q >= |q|^2 (center at origin). Only tool facets within the current
    # upper bound of this plane can improve the minimum. A vertex-only gap can
    # miss contact at a face interior or at crossing edges.
    rel = skin-center
    near = ib_nearest_tri(np.zeros(3), rel)
    d = np.linalg.norm(near, axis=1)
    smooth = float(d.min()-probe.radius)
    if smooth < -probe.error:
        raise IBSolveError("The tissue penetrates the probe's inscribed sphere.")
    candidates = np.flatnonzero(d <= d.min()+probe.error+probe.eps)
    best = np.inf
    for index in candidates:
        if d[index] <= probe.radius and ib_intersects_probe(rel[index], probe.normals, probe.heights):
            raise IBSolveError("A tissue triangle intersects the indenter surface.")
        bound = d[index]-(smooth+probe.error+probe.eps)
        mask = (probe.offsets @ (near[index]/d[index]) >= bound)[probe.faces].any(axis=1)
        b = probe.offsets[probe.faces[mask]]
        if len(b):
            best = min(best, ib_separation(np.broadcast_to(rel[index], b.shape), b))
    if not math.isfinite(best) or best <= 0. or best > smooth+probe.error+probe.eps:
        raise IBSolveError("Could not verify a positive tissue–probe separation.")
    return best, smooth


class IBIndenter:
    """Positive depth is measured from geometric touch, along the inward normal."""
    def __init__(self, row, mesh, ix, units):
        ib_require(mesh.d == 3, "Spherical indentation needs a 3D tetrahedral specimen.")
        self.radius = ib_number(row.get("radius"), "Probe radius", positive=True)
        self.gap = ib_number(row.get("clearance"), "Initial clearance", positive=True)
        self.dhat = ib_number(row.get("dhat"), "Contact distance", positive=True)
        ib_require(self.gap >= self.dhat, "Start with clearance at least the contact distance.")
        self.scale = ib_number(row.get("barrier_mpa", 6.4), "Barrier scale in MPa", positive=True)
        self.formulation = row.get("formulation", "classic")
        ib_require(self.formulation in ("classic", "convergent"), "Unknown contact formulation.")
        # Classical IPC differentiates B(gap^2, dhat^2), giving length^3. With area weighting
        # and IPC's normalized physical barrier the derivative has units of area instead.
        stress = self.scale*units.factor("stress", "MPa")
        self.stiffness = stress if self.formulation == "convergent" else stress/self.dhat
        ib_require(math.isfinite(self.stiffness), "Invalid barrier stiffness.")
        n = ib_number(row.get("segments", 16), "Probe resolution")
        ib_require(n.is_integer() and 3 <= n <= 48, "Use 3–48 subdivisions per quarter circle.")
        self.segments = int(n)
        surface = mesh.x[mesh.facets[ix]]
        placement = row.get("placement", "center")
        ib_require(placement in ("center", "target", "axis"), "Unknown probe placement.")
        if placement != "center":
            ib_require("target" in row, "Supply a touch point on the unloaded surface.")
        if placement == "axis":
            ib_require("axis" in row, "Specify an outward probe axis.")
            direction = ib_vector(row["axis"], "Probe outward axis")
        else:
            direction = mesh.normals[ix]/mesh.area[ix, None]
            ib_require(np.max(np.linalg.norm(direction-direction[0], axis=1)) < 1.e-6,
                       "Choose a planar loading patch or specify an exposed point and outward axis.")
            direction = direction[0]
            ib_require(np.ptp((surface-surface[0, 0]) @ direction) <= mesh.tol,
                       "The target region is not coplanar. Specify a point and outward axis.")
        self.axis = ib_unit(direction, "outward probe axis")
        self.target = (np.average(mesh.mid[ix], weights=mesh.area[ix], axis=0) if placement == "center"
                       else ib_vector(row["target"], "Target point"))
        nearest = ib_nearest_tri(self.target, surface)
        ib_require(np.min(np.linalg.norm(nearest-self.target, axis=1)) <= mesh.tol,
                   "Probe centerline misses the selected region. Choose a point on the unloaded surface.")
        distances = (self.target-mesh.x) @ self.axis
        ib_require(distances.min() >= -mesh.tol, "The probe must face an exposed supporting plane. "
                   "Check target, outward axis and any geometry above the patch.")
        self.limit = min(self.radius, float(distances.max()))
        self.center = self.target + self.axis*(self.radius+self.gap)
        e = np.eye(3)[np.argmin(np.abs(self.axis))]
        tangent = ib_unit(e - (e @ self.axis)*self.axis, "sphere tangent")
        basis = np.array([tangent, np.cross(self.axis, tangent), self.axis])
        sphere, self.faces = ib_probe_sphere(self.segments)
        self.offsets = self.radius*(sphere @ basis)
        self.points = self.center+self.offsets
        self.normals = ib_unit(ib_normals(self.offsets, self.faces, 3), "probe facet")
        self.heights = ib_dot(self.normals, self.offsets[self.faces[:, 0]])
        self.error = self.radius-float(self.heights.min())
        self.eps = 256*np.finfo(float).eps*max(self.radius, np.max(abs(self.points)), mesh.span.max())
        ib_require(self.dhat > self.eps and self.gap > mesh.tol,
                   "The clearance or contact distance is too small for these coordinates. Check model units.")
        ib_require(self.dhat < self.heights.min() and self.dhat < self.radius/self.segments,
                   "Reduce the contact distance relative to the sphere facets to avoid probe self-contact.")

    def check_depth(self, depth):
        ib_require(-self.gap <= depth < self.limit,
                   f"Set indentation from {-self.gap:g} (initial tip) to below {self.limit:g} "
                   "(radius or specimen extent). Zero is geometric touch.")

    def motion(self, depth):
        self.check_depth(depth)
        return -(depth+self.gap)*self.axis

    def export(self, state, dest, move):
        with (dest/"indenter.obj").open("w", encoding="ascii") as out:
            np.savetxt(out, self.points, fmt="v %.17g %.17g %.17g")
            np.savetxt(out, self.faces+1, fmt="f %d %d %d")
        state["geometry"].append(dict(mesh="indenter.obj", is_obstacle=True, surface_selection=99001))
        state["boundary_conditions"]["obstacle_displacements"] = [
            dict(id=99001, value=[f"{v:.17g}*t" if v else 0. for v in move])]
        weighted = self.formulation == "convergent"
        state["contact"] = dict(enabled=True, dhat=self.dhat, friction_coefficient=0.,
                                use_convergent_formulation=weighted, use_improved_max_operator=weighted,
                                use_physical_barrier=weighted, use_area_weighting=weighted)
        state["solver"]["contact"] = dict(barrier_stiffness=self.stiffness)
        # This is the nodal vector in the volume VTU. No separate sampled surface file is needed.
        state["output"]["paraview"]["fields"].append("contact_forces")

    def split(self, data, move):
        """Validate the actual rigid mesh, then pass just the original solid to the P1 reader."""
        p, cells, fields = data["points"], data["cells"], data["point_data"]
        if (set(cells) != {"tet", "tri"} or p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
                or any(cells[k].ndim != 2 or not len(cells[k]) or cells[k].shape[1] != size
                       or not np.issubdtype(cells[k].dtype, np.integer) for k, size in (("tet", 4), ("tri", 3)))):
            raise IBSolveError("Expected the solid and a rigid triangulated probe in the volume VTU.")
        tets, faces = cells["tet"], cells["tri"]
        solid, tool = np.unique(tets), np.unique(faces)
        if (len(solid)+len(tool) != len(p) or len(np.intersect1d(solid, tool))
                or min(solid.min(), tool.min()) < 0 or max(solid.max(), tool.max()) >= len(p)):
            raise IBSolveError("Inconsistent probe and tissue point indices.")
        xyz, order = np.unique(self.points, axis=0, return_index=True)
        loc, index, inv = np.unique(p[tool], axis=0, return_index=True, return_inverse=True)
        if len(tool) != len(self.points) or not np.array_equal(loc, xyz):
            raise IBSolveError("The probe coordinates differ from the exported sphere.")
        lookup = np.empty(len(p), dtype=int)
        lookup[solid] = np.arange(len(solid))
        lookup[tool] = order[inv.ravel()]
        if not np.array_equal(np.sort(ib_face_keys(lookup[faces])), np.sort(ib_face_keys(self.faces))):
            raise IBSolveError("The indenter triangulation changed in the solver output.")
        ids = np.empty(len(tool), dtype=int)
        ids[order] = tool[index]
        for name in ("solution", "contact_forces", "elastic_forces"):
            if name not in fields or fields[name].shape != p.shape or not np.isfinite(fields[name]).all():
                raise IBSolveError(f"Missing or invalid {name} for the contact solve.")
        if not np.allclose(fields["solution"][ids], move, rtol=1.e-8, atol=max(self.eps, 1.e-10*self.dhat)):
            raise IBSolveError("The rigid probe did not follow its prescribed travel.")
        if np.any(fields["elastic_forces"][ids]):
            raise IBSolveError("The exported obstacle carries elastic forces.")
        return dict(points=p[solid], cells=dict(tet=lookup[tets]),
                    point_data={k: v[solid] for k, v in fields.items()}), fields["contact_forces"][ids]

    def verify(self, case, move, u, tissue, tool, tolerance, *, unloaded=False):
        center = self.center+move
        x = case.mesh.x+u
        gap, smooth = ib_probe_gap(x[case.mesh.facets], self, center)
        f = tool.sum(axis=0)
        ft = tissue.sum(axis=0)
        norm = float(np.linalg.norm(tool, axis=1).sum())
        scale = max(norm, np.finfo(float).tiny)
        residual = float(np.linalg.norm(f + ft))/scale
        moment = np.cross(x-center, tissue).sum(axis=0) + np.cross(self.offsets, tool).sum(axis=0)
        torque = float(np.linalg.norm(moment))/scale/self.radius
        if not np.isfinite([residual, torque]).all() or max(residual, torque) > tolerance:
            raise IBSolveError(f"Probe and tissue contact forces disagree. "
                               f"Relative force error {residual:.3g}, moment error {torque:.3g}.")
        if unloaded and (norm or np.any(tissue)):
            raise IBSolveError("Unexpected initial contact. Inspect surface spacing and contact distance.")
        if (norm and gap > self.dhat+self.eps) or (not norm and gap < self.dhat-self.eps):
            raise IBSolveError("The contact force disagrees with the measured probe clearance.")
        if norm and f @ self.axis <= 0:
            raise IBSolveError("The probe reports a noncompressive contact force. Check the loading path.")
        travel = float(-move @ self.axis)
        depth = travel-self.gap
        if depth >= -self.eps and not norm and all(p["kind"] == "fixed" for p in case.parts[1:]):
            raise IBSolveError("The probe reached the specimen without a compressive reaction.")
        factor = case.units.force
        return dict(probe_force=f*factor, contact_force=tissue*factor, tool_force=tool*factor,
                    probe_move=move, contact=dict(depth=depth, travel=travel, gap=gap, sphere_gap=smooth,
                        compression=float(f @ self.axis)*factor, probe_fx=float(f[0])*factor,
                        probe_fy=float(f[1])*factor, probe_fz=float(f[2])*factor,
                        active_probe_nodes=int(np.count_nonzero(np.linalg.norm(tool, axis=1))),
                        active_tissue_nodes=int(np.count_nonzero(np.linalg.norm(tissue, axis=1))),
                        pair_balance=residual, moment_balance=torque))
