"""Houdini inputs are resolved once. Background jobs read only numeric mesh arrays and JSON."""
import hou

_IB_PROBE = ("formulation", "radius", "clearance", "dhat", "barrier_mpa", "segments", "placement", "target", "axis")
_IB_TRIPLES = {"target", "base", "axis", "origin", "direction", "u", "v", "spacing", "rmin", "rmax", "pos", "end"}
_IB_FIELDS = {
    "material": ("materials", ("name", "region", "law", "E", "nu", "c1", "c2", "k", "mu", "alpha",
                               "D", "k1", "k2", "kappa", "angle", "elevation", "pair", "orientation", "base", "axis",
                               "origin", "field", "file", "normal", "normal_file")),
    "case": ("experiments", ("name", "kind", "value", "unit", "region", "support", "direction", "lock",
                              "role", "weight", "source", "file", "map", "nodes", "multiplier", *_IB_PROBE)),
    "extra": ("conditions", ("case", "kind", "value", "unit", "region", "direction", "lock", "nodes", "multiplier")),
    "data": ("channels", ("name", "case", "kind", "component", "scope", "region", "frame", "unit",
                          "sigma", "weight", "rho", "role", "shear", "source", "file", "map", "table", "sop",
                          "attr", "basis", "value", "pos", "end", "probe_component")),
    "variable": ("variables", ("owner", "key", "min", "max", "scale", "regularize", "prior", "prior_sd")),
    "link": ("links", ("first", "second", "sd")),
    "frame": ("frames", ("name", "origin", "u", "v", "spacing")),
    "region": ("regions", ("name", "rmin", "rmax")),
}
_IB_OPTIONS = ("mode", "loss", "threshold", "balance", "starts", "iterations", "seed", "fd",
               "tolerance", "timeout", "limit", "equilibrium", "threads", "profile", "steps", "refine", "noise_runs", "load_steps", "angle_check", "probe_check")
_IB_TUBE = ("sectors", "layers", "rings", "inner", "outer", "length")


def ib_form(node, group):
    count, keys = _IB_FIELDS[group]
    for index in range(1, node.evalParm(count)+1):
        if not node.evalParm(f"{group}_use{index}"):
            continue
        row = {}
        for key in keys:
            name = f"{group}_{key}{index}"
            if key in ("table","map") and not node.parm(name).keyframes():
                row[key] = node.parm(name).unexpandedString()
            else:
                row[key] = list(node.parmTuple(name).eval()) if key in _IB_TRIPLES else node.evalParm(name)
        yield row


def ib_measurement_sop(node, row):
    sop = node.node(row["sop"])
    ib_require(sop and sop.type().category() == hou.sopNodeTypeCategory() and
               not sop.path().startswith(node.path()+"/"), "Choose an independent measurement SOP.")
    geo = sop.geometry()
    ib_require(geo is not None and len(geo.points()) and not sop.errors(), "Empty or invalid tracking SOP.")
    field = row["attr"].strip()
    attr = geo.findPointAttrib(field)
    ib_require(attr is not None and attr.dataType() == hou.attribData.Float and not attr.isArrayType(),
               f"Missing numeric point attribute {field} on the tracking SOP.")
    size = attr.size()
    kind = row["kind"]
    calibrated = row["basis"] == "frame"
    if size > 1 and calibrated:
        ib_require(row["frame"] != "world", "Choose a registered frame for UVW attributes.")
    if size == 1:
        cols = ("value",)
    elif size in (2, 3) and kind == "displacement":
        cols = (("du", "dv", "dw") if calibrated else ("ux", "uy", "uz"))[:size]
    elif size in (3, 6) and kind.removeprefix("image_") in _IB_TENSOR:
        cols = ("exx", "eyy", "exy") if size == 3 else ("exx", "eyy", "ezz", "exy", "exz", "eyz")
        if kind.startswith("image_"):
            ib_require(size == 3, "For an image plane supply the three components uu, vv, uv.")
            cols = ("euu", "evv", "euv")
        elif calibrated:
            cols = ("euu","evv","euv") if size==3 else ("euu","evv","eww","euv","euw","evw")
    else:
        raise IBInputError("Supply a scalar, 2D/3D displacement or a 3/6 component symmetric strain attribute.")
    p = np.frombuffer(geo.pointFloatAttribValuesAsString("P", float_type=hou.numericData.Float64),
                      dtype=np.float64).reshape(-1, 3)
    v = np.frombuffer(geo.pointFloatAttribValuesAsString(field, float_type=hou.numericData.Float64),
                      dtype=np.float64).reshape(-1, size)
    return [dict(x=x[0], y=x[1], z=x[2], id=i, **dict(zip(cols, vals.tolist())))
            for i, (x, vals) in enumerate(zip(p.tolist(), v))]


class IBCapture:
    def __init__(self, node):
        self.node = node
        self.sources = []
        self.geo, self.prims = None, None
        self.tables = {}

    def file(self, raw, kind):
        path = Path(raw.strip()).expanduser()
        ib_require(raw.strip() and path.is_file(), f"Choose a readable {kind} file. Got {raw!r}.")
        self.sources.append(dict(name=path.name, kind=kind, sha256=ib_file_sha(path)))
        return path

    def table(self, row, kind):
        if row["source"] == "csv":
            path = self.file(row["file"], kind)
            if path not in self.tables:
                self.tables[path] = path.read_text(encoding="utf-8-sig")
            text = self.tables[path]
        else:
            text = row["table"]
        return ib_table(text, row["name"], row.get("map", ""), nodal=kind=="nodal boundary")

    def load_mesh(self):
        node, get = self.node, self.node.evalParm
        src = get("mesh_source")
        tube = None
        if src in ("cube", "square"):
            arrays = ib_grid(get("divisions"), 3 if src == "cube" else 2,
                             ib_number(get("size"), "Example size", positive=True))
        elif src == "pad":
            arrays = ib_pad(get("divisions"), ib_number(get("size"), "Pad width", positive=True))
        elif src == "tube":
            tube = {k: get("tube_"+k) for k in _IB_TUBE}
            arrays = ib_tube(**tube)
        elif src == "msh":
            path = self.file(get("msh_file"), "Gmsh")
            x, kind, c, skin, names = _file_domain(str(path))
            mesh = read_msh(str(path))
            ib_require(not mesh.get("duplicate_elements"), "Resolve duplicated mesh elements and tags before fitting.")
            ib_require(not any(d == (3 if kind == "tet" else 2) for d, tag in mesh["shared_groups"]),
                       "Use one unique physical volume ID per cell.")
            arrays = dict(points=x, cells=c, bodies=mesh["cells"][kind]["entity"])
            if skin is not None:
                arrays.update(skin=skin["corners"], tags=skin["entity"])
        elif src == "sop":
            x, kind, c, geo = _sop_domain(node)
            self.geo = geo
            if kind == "tet":
                self.prims = np.array([p.number() for p in geo.iterPrims() if p.type() == hou.primType.Tetrahedron])
            else:
                self.prims = np.arange(len(c))
            _, entities = _sop_volume_tags(geo, (get("body_attribute"),))
            ib_require(entities is not None or not get("body_attribute").strip() or
                       get("body_attribute") == "Entity", "Missing integer primitive material attribute.")
            arrays = dict(points=x, cells=c, bodies=(entities[self.prims] if entities is not None
                                                      else np.ones(len(c), dtype=int)))
            for prefix, groups, n in (("nodes_", geo.pointGroups(), len(x)),
                                      ("cells_", geo.primGroups(), geo.intrinsicValue("primitivecount"))):
                for group in groups:
                    key = prefix+group.name().lower()
                    ib_require(key not in arrays, f"Group names conflict ignoring case at {group.name()}.")
                    mask = np.zeros(n, dtype=bool)
                    elems = group.points() if prefix == "nodes_" else group.prims()
                    mask[[p.number() for p in elems]] = True
                    arrays[key] = mask if prefix == "nodes_" else mask[self.prims]
        else:
            raise IBInputError("Choose a mesh source.")
        if src in ("msh", "sop"):
            ib_require(kind in ("tri", "tet"), "Use planar triangles or volume tetrahedra for calibration.")
            arrays["points"] = arrays["points"] * ib_number(get("mesh_scale"), "Coordinate scale", positive=True)
            if get("body_file").strip():
                path = self.file(get("body_file"), "element IDs")
                arrays["bodies"] = np.loadtxt(path, dtype=np.int64, ndmin=1)
            if get("side_file").strip():
                path = self.file(get("side_file"), "sideset")
                sides = np.loadtxt(path, dtype=np.int64, ndmin=2)
                arrays.update(tags=sides[:, 0], skin=sides[:, 1:], strict_skin=np.array([True]))
        return arrays, tube

    def materials(self, arrays):
        layers = []
        for i, row in enumerate(ib_form(self.node, "material"), 1):
            law = row["law"]
            m = {k: row[k] for k in ("name", "region", "law", *_IB_LAWS[law][1])}
            if law in ("hgo", "goh"):
                m.update({k: row[k] for k in ("pair", "orientation", "axis", "origin", "base")})
                if row["orientation"] == "field":
                    arrays["fiber_"+str(i)] = self.vectors(row["file"], row["field"], "reference fibers")
                    if row["normal_file"].strip() or row["normal"].strip():
                        arrays["fiber_normal_"+str(i)] = self.vectors(row["normal_file"],row["normal"],"sheet normals")
            layers.append(m)
        return layers

    def vectors(self, file, name, label):
        if file.strip():
            path = self.file(file,label)
            return np.loadtxt(path, dtype=float, delimiter="," if path.suffix.lower()==".csv" else None, ndmin=2)
        field = self.geo.findPrimAttrib(name) if self.geo and name else None
        ib_require(field and field.size() == 3 and field.dataType() == hou.attribData.Float and not field.isArrayType(),
                   f"Choose a file or a vector primitive attribute for {label}.")
        vectors = self.geo.primFloatAttribValuesAsString(name, float_type=hou.numericData.Float64)
        return np.frombuffer(vectors,dtype=np.float64).reshape(-1,3)[self.prims]

    def cases(self):
        cases = []
        for row in ib_form(self.node, "case"):
            default = {k: v for k, v in row.items() if k not in ("file", "source", "map")}
            if row["kind"] != "indentation":
                for key in _IB_PROBE:
                    default.pop(key)
            elif row["placement"] != "axis":
                default.pop("axis")
                if row["placement"] == "center":
                    default.pop("target")
            if row["source"] == "single":
                cases.append(default)
                continue
            for line in self.table(row, "load series"):
                ib_require("case" in line and "value" in line, "Each load-series row needs case and value.")
                allowed = {"case", "kind", "role", "region", "support", "lock", "value", "weight",
                           "dx", "dy", "dz", "unit", "enabled", "note"}
                ib_require(not set(line)-allowed, f"Unknown load columns {sorted(set(line)-allowed)}. "
                           "Map extra columns to a dash to exclude them.")
                entry = dict(default, name=line["case"])
                for k in ("kind", "role", "region", "support", "lock", "value", "weight", "unit"):
                    if k in line:
                        entry[k] = line[k]
                entry["kind"] = entry["kind"].strip().lower()
                ib_require((entry["kind"] == "indentation") == (row["kind"] == "indentation"),
                           "Set up a dedicated Spherical Indentation series for a single probe geometry.")
                if entry["kind"] == "indentation":
                    ib_require(not any(k in line for k in ("dx", "dy", "dz", "lock")),
                               "The probe axis is set on Experiments. Remove direction and lock columns.")
                if entry["kind"] in ("tracked", "nodal"):
                    ib_require(row["kind"] == entry["kind"],
                               "Set the nodal load kind on Experiments so its readings file is visible.")
                    entry["multiplier"] = entry.pop("value")
                if any(k in line for k in ("dx", "dy", "dz")):
                    entry["direction"] = [line.get(k, 0) for k in ("dx", "dy", "dz")]
                cases.append(entry)
        for row in ib_form(self.node, "extra"):
            target = row.pop("case").strip()
            entries = [c for c in cases if target in ("*", c["name"])]
            ib_require(entries, f"Additional load references absent case {target!r}.")
            for c in entries:
                c.setdefault("extra", []).append(dict(row))
        for c in cases:
            for bc in [c, *c.get("extra", [])]:
                path = bc.pop("nodes", "")
                if bc["kind"] in ("tracked", "nodal"):
                    data = self.table(dict(name=c["name"], source="csv", file=path), "nodal boundary")
                    bc["samples"] = [r for r in data if r.get("case", c["name"]) == c["name"]]
                    ib_require(all("case" in r for r in data) or all("case" not in r for r in data),
                               "Specify a case for every nodal row or none.")
                    ib_require(bc["samples"], f"No nodal readings for case {c['name']!r}.")
        return cases

    def channels(self):
        channels = []
        for row in ib_form(self.node, "data"):
            ch = {k: row[k] for k in ("name", "case", "kind", "component", "scope", "region", "frame",
                                        "unit", "weight", "sigma", "rho", "shear", "role")}
            if row["kind"] == "probe_force":
                ib_require(row["source"] != "sop", "Use a load cell table, file or value for the indenter force.")
                ch.update(component=row["probe_component"], region="all", scope="auto")
            if row["source"] == "single":
                record = {"value": row["value"]}
                if ch["scope"] == "point" or row["kind"] in _IB_GAUGES:
                    record.update(dict(zip("xyz", row["pos"])))
                    if row["kind"] in _IB_GAUGES:
                        record.update(dict(zip(("x2", "y2", "z2"), row["end"])))
                ch["rows"] = [record]
            elif row["source"] == "sop":
                ch["rows"] = ib_measurement_sop(self.node, row)
            else:
                ch["rows"] = self.table(row, "measurements")
            # A channel-level grip default should never constrain an explicit image/marker location.
            for measurement in ch["rows"]:
                if any(k in measurement for k in ("x", "i", "point", "probe_force", "probe_fx", "probe_fy",
                                                   "probe_fz")) or measurement.get("kind") == "probe_force":
                    measurement.setdefault("region", "all")
                if measurement.get("kind") == "probe_force" and row["kind"] != "probe_force":
                    measurement.setdefault("component", "axial")
            channels.append(ch)
        return channels

    def collect(self):
        node = self.node
        arrays, tube = self.load_mesh()
        spec = dict(schema=1, settings={k: node.evalParm(k) for k in _IB_OPTIONS},
                    units={k: node.evalParm(k+"_unit") for k in ("length", "stress", "force")},
                    regions=[dict(name=r["name"], min=r["rmin"], max=r["rmax"]) for r in ib_form(node, "region")],
                    materials=self.materials(arrays), cases=self.cases(), channels=self.channels(),
                    frames=list(ib_form(node, "frame")), variables=[], links=list(ib_form(node, "link")))
        if node.evalParm("example") == "indentation" and spec["channels"]:
            presets = json.loads(node.type().definition().sections()["Examples.json"].contents())
            tables = {ch["name"]:ib_table_text(ch["rows"]) for ch in presets["indentation"]["channels"]}
            if all(row["source"] == "table" and row["table"] == tables.get(row["name"])
                   for row in ib_form(node, "data")):
                spec["synthetic_source"] = "Spherical indentation"
        # Keep direct solves byte-compatible with snapshots written before load ramps.
        if spec["settings"]["probe_check"] == "off":
            del spec["settings"]["probe_check"]
        if not spec["settings"]["angle_check"]:
            del spec["settings"]["angle_check"]
        if spec["settings"]["load_steps"] == 1:
            del spec["settings"]["load_steps"]
        spec["units"]["thickness"] = node.evalParm("thickness")
        if tube is not None:
            spec["tube"] = tube
        for row in ib_form(node, "variable"):
            owners = row["owner"].split(",")
            variable = dict(target=",".join(o.strip()+"."+row["key"] for o in owners),
                            min=row["min"], max=row["max"], scale=row["scale"])
            if row["regularize"]:
                variable.update(prior=row["prior"], prior_sd=ib_number(row["prior_sd"], "Prior SD", positive=True))
            spec["variables"].append(variable)
        return spec, arrays
