"""Parameter domains, classic solid laws and symmetric fiber families."""
_IB_LAWS = {
    "linear": ("LinearElasticity", ("E", "nu")),
    "neo": ("NeoHookean", ("E", "nu")),
    "corot": ("FixedCorotational", ("E", "nu")),
    "mr": ("MooneyRivlin", ("c1", "c2", "k")),
    "ogden": ("UnconstrainedOgden", ("alpha", "mu", "D")),
    "hgo": ("MaterialSum", ("E", "nu", "k1", "k2", "angle", "elevation")),
    "goh": ("MaterialSum", ("E", "nu", "k1", "k2", "angle", "elevation", "kappa")),
}
_IB_DEFAULTS = {"E": 100., "nu": .3, "c1": 18., "c2": 7., "k": 100., "alpha": 2., "mu": 50.,
                "D": .01, "k1": 50., "k2": 3., "angle": 25., "elevation": 0., "kappa": .1}


def ib_check_value(key, value, name):
    v = ib_number(value, name)
    if key == "nu":
        ib_require(-1 < v < .5, f"{name} needs −1 < ν < 0.5.")
    elif key == "kappa":
        ib_require(0 <= v <= 1./3, f"{name} dispersion must be in [0, 1/3].")
    elif key == "elevation":
        ib_require(-90. < v < 90., f"{name} needs an elevation strictly between −90° and 90°.")
    elif key == "c2":
        ib_require(v >= 0, f"{name} must be nonnegative.")
    elif key not in ("angle", "load"):
        ib_require(v > 0, f"{name} must be positive.")
    return v


class IBMaterials:
    def __init__(self, mesh, materials):
        self.mesh = mesh
        self.tags = np.zeros(len(mesh.c), dtype=np.int32)
        self.initial = {}
        self.layers = []
        self.fiber_bases = {}
        default = 0
        ib_require(materials, "Add at least one material.")
        names = set()
        for i, m in enumerate(materials, 1):
            name = ib_name(m["name"], "Material")
            ib_require("." not in name and name not in names, "Use unique material names without dots.")
            names.add(name)
            law = m["law"]
            ib_require(law in _IB_LAWS, f"Unsupported material {law}.")
            for key in _IB_LAWS[law][1]:
                path = name+"."+key
                self.initial[path] = ib_check_value(key, m.get(key, _IB_DEFAULTS[key]), path)
            tag = m.get("region", "all").strip()
            if tag == "all":
                ib_require(not default, "Only one material can cover all remaining elements.")
                default = i
            else:
                assigned = mesh.select(tag)
                ib_require(not np.any(self.tags[assigned]), f"Overlapping material regions at {name}.")
                self.tags[assigned] = i
            self.layers.append((name, law, bool(m.get("pair", False)), m))
        if default:
            self.tags[self.tags == 0] = default
        ib_require(np.all(self.tags), "Some cells have no material. Add a material for all remaining cells.")
        layouts = {(law, pair if law in ("hgo", "goh") else False) for name, law, pair, m in self.layers}
        ib_require(len(layouts) == 1, "For regional fits use a common constitutive law and family layout. "
                   "Coefficients and fiber frames may vary by region.")
        for i, (name, law, pair, m) in enumerate(self.layers, 1):
            mask = self.tags == i
            ib_require(mask.any(), f"Material {name} has no elements.")
            if law not in ("hgo", "goh"):
                continue
            ib_require(mesh.d == 3, "Use tetrahedra for anisotropic fiber materials. "
                       "You can still compare against 2D tracking.")
            source = m.get("orientation", "constant")
            axis = ib_unit(ib_vector(m.get("axis", [0, 0, 1]), "Rotation axis"), "rotation axis")
            if source == "cylinder":
                origin = ib_vector(m.get("origin", [0, 0, 0]), "Cylinder center")
                r = mesh.centers[mask]-origin
                r -= (r@axis)[:, None]*axis
                normal = ib_unit(r, "radial axis at a cell center")
                base = ib_unit(np.cross(axis, normal), "circumferential fiber")
                cross = np.broadcast_to(axis, base.shape)
            elif source in ("constant", "field"):
                if source == "field":
                    key = "fiber_"+str(i)
                    ib_require(key in mesh.arrays and mesh.arrays[key].shape == (len(mask), 3),
                               f"{name} needs one reference vector per cell.")
                    v = mesh.arrays[key][mask]
                    local = "fiber_normal_"+str(i)
                    if local in mesh.arrays:
                        ib_require(mesh.arrays[local].shape == (len(mask),3),
                                   f"{name} needs one normal per cell.")
                        axis = ib_unit(mesh.arrays[local][mask], "local sheet normal")
                else:
                    v = ib_vector(m.get("base", [1, 0, 0]), "Reference fiber")
                base = ib_unit(v, "reference fiber")
                cross = ib_unit(np.cross(axis, base), "fiber rotation plane (choose a transverse axis)")
            else:
                raise IBInputError("Unknown fiber frame.")
            self.fiber_bases[name] = (mask, base, cross)

    def stress_scale(self, physical):
        """A matrix stress scale in native units, independent of the force display unit."""
        scales = []
        for name, law, _, _ in self.layers:
            if law == "mr":
                scales.append(6.*(physical[name+".c1"]+physical[name+".c2"]))
            elif law == "ogden":
                scales.append(3.*physical[name+".mu"])
            else:
                scales.append(physical[name+".E"])
        return min(scales)

    def fiber_fields(self, physical):
        if not self.fiber_bases:
            return []
        fields = [np.zeros((len(self.tags), 3)) for _ in range(2 if self.layers[0][2] else 1)]
        for name, (mask, base, cross) in self.fiber_bases.items():
            theta = math.radians(physical[name+".angle"])
            tilt = math.radians(physical[name+".elevation"])
            transverse = np.cross(base,cross)
            for j, field in enumerate(fields):
                plane = math.cos(theta)*base + (1-2*j)*math.sin(theta)*cross
                field[mask] = math.cos(tilt)*plane + math.sin(tilt)*transverse
        return fields

    def render(self, physical, directory):
        fibers = self.fiber_fields(physical)
        mapped = bool(fibers) and (len(self.layers) > 1 or self.layers[0][3].get("orientation", "constant")
                                   != "constant")
        if mapped:
            with (directory/"fibers.vtk").open("w", encoding="ascii") as handle:
                handle.write("# vtk DataFile Version 3.0\nInverse fibers\nASCII\nDATASET UNSTRUCTURED_GRID\n")
                handle.write(f"CELL_DATA {len(self.tags)}\n")
                for j, field in enumerate(fibers):
                    handle.write(f"VECTORS FAMILY{j} double\n")
                    np.savetxt(handle, field, fmt="%.17g")
        materials = []
        for i, (name, law, pair, m) in enumerate(self.layers, 1):
            token, keys = _IB_LAWS[law]
            props = {k: physical[name+"."+k] for k in keys}
            if law in ("hgo", "goh"):
                models = [dict(type="NeoHookean", E=props["E"], nu=props["nu"], rho=1.)]
                for j, field in enumerate(fibers):
                    direction = (dict(type="per_element_file", path="fibers.vtk", field=f"FAMILY{j}")
                                 if mapped else field[0].tolist())
                    row = dict(type="HGOFiber" if law == "hgo" else "HGODispersion",
                               fiber_direction=direction, k1=props["k1"], k2=props["k2"])
                    if law == "goh":
                        row["kappa"] = props["kappa"]
                    models.append(row)
                props = dict(models=models)
            elif law == "ogden":
                props = dict(alphas=[props["alpha"]], mus=[props["mu"]], Ds=[props["D"]])
            materials.append(dict(type=token, id=i, rho=1., **props))
        if len(materials) == 1:
            materials[0].pop("id")
            return materials[0]
        return materials


class IBParameters:
    """Optimize in a bounded unit box. One variable can be tied across several named regions."""
    def __init__(self, study, variables, links):
        self.initial = dict(study.materials.initial)
        self.initial.update({c.name+".load": c.amplitude for c in study.cases if c.role == "fit"})
        self.names, self.paths, self.logs, self.bounds = [], [], [], []
        self.priors, self.links = [], []
        taken = set()
        for row in variables:
            paths = [p.strip() for p in row["target"].split(",")]
            ib_require(len(paths) == len(set(paths)), "Repeated target within a linked variable.")
            self.paths.append(paths)
            name = paths[0]
            self.names.append(name)
            key = name.rsplit(".", 1)[-1]
            for p in paths:
                ib_require(p in self.initial and p.rsplit(".", 1)[-1] == key,
                           f"Unknown or mismatched target {p!r}. Choose an active coefficient or training load.")
                ib_require(p not in taken, f"{p} is already being fitted.")
                ib_require(self.initial[p] == self.initial[name],
                           f"Set the same starting value for tied parameters {p} and {name}.")
                taken.add(p)
            lo, hi = [ib_check_value(key, row[k], name+" "+k) for k in ("min", "max")]
            ib_require(lo < hi and lo <= self.initial[name] <= hi,
                       f"Start {name} inside increasing bounds [{lo:g}, {hi:g}].")
            if key == "angle":
                paired = any(pair and n+".angle" in paths for n, law, pair, m in study.materials.layers)
                ib_require((not paired and hi-lo <= 180.) or (paired and 0 <= lo < hi <= 90.),
                           "Use 0°–90° for symmetric pairs and at most one half-turn for a single family.")
            if key == "load":
                units = {c.kind for c in study.cases if c.name+".load" in paths}
                ib_require(len(units) == 1, "Tied loads must represent the same physical quantity.")
                for case in study.cases:
                    if case.name+".load" in paths and case.probe:
                        case.probe.check_depth(lo)
                        case.probe.check_depth(hi)
            scale = row.get("scale", "auto")
            ib_require(scale in ("auto", "linear", "log"), f"Unknown variable scale for {name}.")
            log = (lo > 0 and key not in ("nu", "angle", "elevation", "kappa", "alpha", "load")
                   if scale == "auto" else scale == "log")
            ib_require(not log or lo > 0, f"Logarithmic bounds for {name} must be positive.")
            self.logs.append(log)
            self.bounds.append((lo, hi))
            if row.get("prior_sd", 0) != 0:
                sd = ib_number(row["prior_sd"], name+" prior SD", positive=True)
                self.priors.append((name, ib_number(row["prior"], name+" prior"), sd))
        self.active = taken
        self.count = len(self.names)
        self.logs = np.asarray(self.logs, dtype=bool)
        self.bounds = np.array(self.bounds, dtype=float).reshape(-1, 2)
        self.box = self.bounds.copy()
        self.box[self.logs] = np.log(self.box[self.logs])
        with np.errstate(over="ignore"):
            self.width = self.box[:, 1]-self.box[:, 0]
        ib_require(np.all(np.isfinite(self.width) & (self.width > 0)),
                   "Adjust variable bounds. Each interval needs a finite, positive width on its search scale.")
        for link in links:
            a, b = link["first"], link["second"]
            ib_require(a in self.initial and b in self.initial and a != b and (a in taken or b in taken)
                       and a.rsplit(".", 1)[-1] == b.rsplit(".", 1)[-1] != "load",
                       "Smoothness links need the same coefficient in two distinct materials.")
            self.links.append((a, b, ib_number(link["sd"], "Regional difference SD", positive=True)))
        self.start = self.encode(self.initial)

    def encode(self, values):
        raw = np.array([values[name] for name in self.names], dtype=float)
        raw[self.logs] = np.log(raw[self.logs])
        return np.clip((raw-self.box[:, 0])/self.width, 0., 1.)

    def decode(self, q):
        v = self.box[:, 0]+q*self.width
        v[self.logs] = np.exp(v[self.logs])
        v = np.clip(v, self.bounds[:, 0], self.bounds[:, 1])
        out = self.initial.copy()
        for group, x in zip(self.paths, v):
            out.update({p: float(x) for p in group})
        return out

    def penalty(self, values):
        return [(values[p]-mu)/sd for p, mu, sd in self.priors] + [
            (values[a]-values[b])/sd for a, b, sd in self.links]


def ib_boundary_field(row, ids, mesh, units):
    """Force is a nodal total. Measured motion constrains just the supplied Cartesian components."""
    force = row["kind"] == "nodal"
    names = ["f"+a if force else "u"+a for a in "xyz"[:mesh.d]]
    lookup = {int(n): k for k, n in enumerate(ids)}
    values = np.zeros((len(ids), 3))
    existing = set()
    axes = None
    table = row.get("samples", [])
    ib_require(table, "Supply a nonempty table of boundary readings.")
    for sample in table:
        extra = set(sample) - {"case", "id", "point", "enabled", "unit", "note", *names}
        ib_require(not extra, f"Unknown nodal load column {sorted(extra)}. Use point and {', '.join(names)}.")
        node = ib_number(sample.get("point"), "Boundary point ID")
        ib_require(node.is_integer() and node in lookup and node not in existing,
                   f"Missing, duplicated or off-region boundary point {node}. Use zero-based input node numbers.")
        existing.add(node)
        active = tuple(k in sample for k in names)
        if axes is None:
            axes = active
        ib_require(any(active) and active == axes, "Use the same nonempty set of boundary components per row.")
        scale = units.factor("force" if force else "length", sample.get("unit", row.get("unit", "")))
        for d, k in enumerate(names):
            if active[d]:
                values[lookup[int(node)], d] = ib_number(sample[k], k)*scale
    if force:
        values /= units.force*mesh.thickness
    else:
        missing = set(lookup) - existing
        if missing:
            # Midpoint refinement preserves all original point numbers and edge endpoints.
            for node in tuple(missing):
                if not hasattr(mesh, "parents") or node not in mesh.parents:
                    continue
                a,b = mesh.parents[node]
                if a in existing and b in existing:
                    values[lookup[node]] = .5*(values[lookup[a]]+values[lookup[b]])
                    missing.remove(node)
            ib_require(not missing, f"Boundary motion is missing {len(missing)} nodes including {sorted(missing)[:4]}.")
    return values, np.array(list(axes)+[False]*(3-mesh.d), dtype=bool)


class IBCase:
    """One independent static experiment, optionally with several driven boundaries."""
    def __init__(self, raw, mesh, units):
        self.mesh, self.units = mesh, units
        self.name = ib_name(raw["name"], "Case")
        self.role = raw.get("role", "fit")
        ib_require(self.role in ("fit", "check"), f"Choose fit or check for {self.name}.")
        self.weight = ib_number(raw.get("weight", 1.), self.name+" weight", positive=True)
        self.sides = np.zeros(len(mesh.facets), dtype=np.int32)
        self.controlled = np.zeros_like(mesh.x, dtype=bool)
        self.controlled[:, mesh.d:] = True
        self.parts = []
        self.dof = []
        self.kind = raw["kind"].strip().lower()
        ib_require(self.kind != "fixed", "Use a load or motion as the primary experiment. Add fixed supports separately.")
        self.region = raw["region"].lower().strip()
        self.follow = False
        self.probe = None
        for row in [raw] + [dict(kind="fixed", region=r) for r in raw.get("support", "xmin").split(",")
                            if r.strip()] + list(raw.get("extra", [])):
            kind = row["kind"].strip().lower()
            ib_require(kind in ("fixed", "force", "pressure", "traction", "displacement", "tracked", "nodal", "indentation"),
                       f"Unknown loading condition {kind}.")
            label = row["region"].strip().lower()
            ix = mesh.select(label, True)
            tag = len(self.parts)+1
            # A probe target sets a centerline. It applies no boundary condition to those facets.
            if kind != "indentation":
                ib_require(not np.any(self.sides[ix]),
                           f"{self.name} has overlapping boundary faces at {label}. Split them into disjoint sets.")
                self.sides[ix] = tag
            ids = np.unique(mesh.facets[ix])
            val = ib_number(row.get("value", 0.), self.name+" load")
            if kind in ("tracked", "nodal"):
                val = ib_number(row.get("multiplier",1.), "Nodal field scale")
            elif kind != "fixed":
                val *= units.factor(_IB_OBS_KIND[kind], row.get("unit", ""))
            else:
                ib_require(val == 0, "Fixed supports have zero travel. Use a displacement for other values.")
            direction = np.zeros(3)
            field = None
            if kind == "indentation":
                ib_require(not self.parts, "Choose spherical indentation as the primary experiment.")
                self.probe = IBIndenter(row, mesh, ix, units)
                self.probe.check_depth(val)
                direction = -self.probe.axis
            elif kind in ("tracked", "nodal"):
                field, supplied = ib_boundary_field(row, ids, mesh, units)
                if kind == "tracked":
                    ib_require(not any(p["kind"]=="tracked" and np.intersect1d(ids,p["nodes"]).size
                                       for p in self.parts), "Tracked regions cannot share nodes.")
            elif kind not in ("fixed", "pressure"):
                direction = ib_unit(ib_vector(row.get("direction", [1, 0, 0]), "Load direction"),
                                    "load direction")
                ib_require(mesh.d == 3 or direction[2] == 0., "A 2D load cannot point out of the XY plane.")
            if kind in ("fixed", "displacement", "tracked"):
                lock = "all" if kind == "tracked" else row.get("lock", "all").lower()
                if lock == "all":
                    lock = "xyz"[:mesh.d]
                ib_require(lock and all(a in "xyz"[:mesh.d] for a in lock), "Unknown constrained axes.")
                dims = supplied if kind == "tracked" else np.array([a in lock for a in "xyz"])
                ib_require(not direction[~dims].any(), f"{label} moves in an unlocked direction.")
                if kind in ("displacement", "tracked") and np.any(self.controlled[ids][:, dims]):
                    raise IBInputError(f"Displacement conditions share locked nodes on {label}. Use separate grips.")
                if kind == "fixed":
                    for member in self.parts:
                        if member["kind"] in ("displacement","tracked") and np.any(member["dims"] & dims):
                            ib_require(not np.intersect1d(ids, member["nodes"]).size,
                                       f"Support {label} shares locked nodes with a moving grip.")
                self.controlled[np.ix_(ids, dims)] = True
                self.dof.append((ids, dims, len(self.parts)))
            else:
                dims = None
            self.follow |= kind == "pressure"
            self.parts.append(dict(kind=kind, region=label, ix=ix, nodes=ids, direction=direction,
                                   value=val, dims=dims, field=field, tag=tag, area=float(mesh.area[ix].sum())))
        self.amplitude = self.parts[0]["value"]
        if self.probe:
            element, weights = mesh.locate([self.probe.target])[0][0]
            incident = mesh.c[element][weights > 1.e-7]
            normal = abs(self.probe.axis) > 1.e-9
            ib_require(not self.controlled[incident][:, normal].all(),
                       "The tissue at the touch point is constrained along the probe axis. Choose a free patch.")
        self._rigid_motion()

    def _rigid_motion(self):
        mesh = self.mesh
        p = mesh.components
        for root in np.unique(p):
            ids, dim = np.nonzero((p[:, None] == root) & self.controlled[:, :mesh.d])
            if len(ids) < (3 if mesh.d == 2 else 6):
                raise IBInputError(f"{self.name} lacks supports on a connected component near node {root}.")
            x = mesh.x[ids]
            x = (x-x.mean(axis=0))/mesh.span.max()
            trans = np.eye(3)[dim]
            rot = np.cross(x, trans)
            a = np.c_[trans, rot] if mesh.d == 3 else np.c_[trans[:, :2], rot[:, 2]]
            ib_require(np.linalg.matrix_rank(a) == a.shape[1],
                       f"{self.name} leaves a rigid translation or rotation free near node {root}.")

    def boundary(self, physical, directory=None, incremental=False):
        d = self.mesh.d
        blocks = {"rhs": [0.]*d}
        vals = []
        tags, nodal = {}, {}

        def tag(point):
            return tags.setdefault(int(point), len(self.parts)+1+len(tags))

        for i, part in enumerate(self.parts):
            k = part["kind"]
            val = physical.get(self.name+".load", self.amplitude) if i == 0 else part["value"]
            if k == "indentation":
                vals.append(self.probe.motion(val))
                continue
            if k == "tracked":
                value = val*part["field"]
                for point, v in zip(part["nodes"], value):
                    blocks.setdefault("dirichlet_boundary", []).append(
                        dict(id=tag(point), value=v[:d].tolist(), dimension=part["dims"][:d].tolist()))
                vals.append(value)
                continue
            if k == "nodal":
                value = val*part["field"]
                # PolyFEM takes the first file match per node. Sum shared edge/corner loads once.
                for node, v in zip(part["nodes"], value):
                    nodal[int(node)] = nodal.get(int(node), 0.) + v[:d]
                vals.append(value)
                continue
            if k == "pressure":
                # PolyFEM uses outward traction. The experiment uses pressure positive into the solid.
                target = "pressure_boundary"
                value = -val
                data = {"value": value}
            else:
                value = part["direction"] * val
                if k in ("fixed", "displacement"):
                    target = "dirichlet_boundary"
                    data = {"value": value[:d].tolist(), "dimension": part["dims"][:d].tolist()}
                else:
                    target = "neumann_boundary"
                    if k == "force":
                        value = value/(part["area"]*self.units.force)
                    data = {"value": value[:d].tolist()}
            blocks.setdefault(target, []).append(dict(id=part["tag"], **data))
            vals.append(value)
        if nodal:
            if incremental:
                blocks["nodal_neumann_boundary"] = [dict(id=tag(n), value=v.tolist()) for n, v in nodal.items()]
            else:
                blocks["nodal_neumann_boundary"] = ["node_forces.txt"]
                if directory is not None:
                    np.savetxt(directory/"node_forces.txt", [[n, *v] for n, v in nodal.items()],
                               fmt="%d"+" %.17g"*d)
        if tags and directory is not None:
            np.savetxt(directory/"controlled_nodes.txt", [(i, n) for n, i in tags.items()], fmt="%d")
        return blocks, vals

    def reactions(self, u, elastic, vals, tolerance, pressure=None, stress_scale=0., contact=None):
        """Recover grip-on-specimen force. Include distributed loads even at constrained nodes."""
        mesh = self.mesh
        free = ~self.controlled
        applied = np.zeros_like(mesh.x)
        follower = np.zeros_like(mesh.x) if self.follow else None
        work_scale = 0.
        for part, v in zip(self.parts, vals):
            if part["kind"] == "indentation":
                if contact is None:
                    raise IBSolveError("Missing nodal contact forces on the specimen.")
                applied += contact
                work_scale += float(np.linalg.norm(contact, axis=1).sum())
                continue
            if part["kind"] in ("fixed", "displacement", "tracked"):
                ids, axes = part["nodes"], part["dims"]
                if not np.allclose(u[ids][:, axes], v[...,axes], atol=1e-8*mesh.span.max(), rtol=1e-7):
                    raise IBSolveError(f"{self.name} displacement constraint was not satisfied.")
                continue
            if part["kind"] == "nodal":
                applied[part["nodes"]] += mesh.thickness*v
                work_scale += mesh.thickness*float(np.linalg.norm(v, axis=1).sum())
                continue
            ix = part["ix"]
            faces = mesh.facets[ix]
            if part["kind"] == "pressure":
                total = ib_normals(mesh.x+u, faces, mesh.d) * mesh.thickness * v
                np.add.at(follower, faces, total[:, None, :]/mesh.d)
            else:
                total = mesh.area[ix, None] * v
            work_scale += float(np.linalg.norm(total, axis=1).sum())
            np.add.at(applied, faces, total[:, None, :]/mesh.d)
        if self.follow and pressure is not None:
            reference = max(float(np.linalg.norm(follower)), np.finfo(float).tiny)
            if np.linalg.norm(mesh.thickness*pressure-follower) > 1.e-7*reference:
                raise IBSolveError(f"{self.name} pressure export disagrees with the current surface load. "
                                   "Check the pressure sign, mesh order and solver revision.")
        internal = elastic * mesh.thickness
        net = internal + applied
        # A zero load and exactly zero displacement give zero analytic stress for every supported law.
        # Discard only roundoff in that state. A corrupt force field must still fail, even at rest.
        if (not np.any(u) and not np.any(applied)
                and not any(np.any(v) for v, p in zip(vals, self.parts) if p["kind"] != "indentation")):
            scale = stress_scale * mesh.span.max()**(mesh.d-1) * mesh.thickness
            residual = float(np.linalg.norm(internal))
            if not np.isfinite(residual) or residual > 256.*np.finfo(float).eps*scale:
                raise IBSolveError(f"{self.name} has nonzero internal forces in an unloaded resting state.")
            return np.zeros_like(net), 0.
        scale = max(work_scale, float(np.linalg.norm(net*self.controlled, axis=1).sum()),
                    float(np.linalg.norm(internal)), np.finfo(float).tiny)
        balance = max(float(np.linalg.norm(net[free])), float(np.linalg.norm(internal.sum(axis=0))))/scale
        if self.probe:
            # Check the actual support resultant against contact and all other external loads.
            imbalance = applied.sum(axis=0) - (net*self.controlled).sum(axis=0)
            balance = max(balance, float(np.linalg.norm(imbalance))/scale)
        if not np.isfinite(balance) or balance > tolerance:
            raise IBSolveError(f"{self.name} failed independent force balance ({balance:.3g} relative, "
                               f"limit {tolerance:g}). Inspect the mesh, load and solver log.")
        return -net*self.controlled*self.units.force, balance
