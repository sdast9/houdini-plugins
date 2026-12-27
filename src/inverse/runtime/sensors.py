"""Measurement conventions. All locations refer to the unloaded, registered configuration."""
_IB_TENSOR = ("green", "small", "log", "almansi")
_IB_VECTORS = ("displacement", "position", "force", "moment", "nominal_stress", "probe_force")
_IB_GAUGES = ("distance", "extension", "gauge")
_IB_TOTALS = ("volume", "volume_change", "volume_ratio", "area", "area_change", "area_ratio",
              "cavity_volume", "contact_pressure", "force", "nominal_stress", "moment", "probe_force")
_IB_COLUMNS = {
    **{"u"+k: ("displacement", k) for k in "xyz"},
    **{"d"+k: ("displacement", k) for k in "uvw"},
    **{"f"+k: ("force", k) for k in "xyz"},
    "probe_force": ("probe_force", "axial"),
    **{"probe_f"+k: ("probe_force", k) for k in "xyz"},
    **{"m"+k: ("moment", k) for k in "xyz"},
    **{"e"+k: ("strain", k) for k in ("xx", "yy", "zz", "xy", "xz", "yz",
                                        "uu", "vv", "ww", "uv", "uw", "vw", "tt", "aa", "rr", "ta", "ra", "rt")},
    **{k: (k, "") for k in ("pressure", "contact_pressure", "distance", "extension", "gauge",
                              "volume", "volume_ratio", "volume_change", "area", "area_change",
                              "area_ratio", "cavity_volume", "jacobian")},
}
_IB_META = set(("name", "enabled", "case", "kind", "component", "region", "scope", "frame", "id",
                "role", "unit", "sigma", "weight", "value", "shear", "coord_unit", "note", "group", "rho"))
_IB_COORD = {"x", "y", "z", "i", "j", "k", "x2", "y2", "z2", "i2", "j2", "k2", "point"}


class IBFrame:
    def __init__(self, row):
        self.origin = ib_vector(row.get("origin", [0, 0, 0]), "Image origin")
        u = ib_unit(ib_vector(row.get("u", [1, 0, 0]), "U direction"), "image U")
        v = ib_unit(ib_vector(row.get("v", [0, 1, 0]), "V direction"), "image V")
        ib_require(abs(u@v) < 1e-5, "Image U and V must be orthogonal unit directions in model coordinates.")
        w = ib_unit(np.cross(u, v), "image normal")
        self.axes = np.array([u, np.cross(w, u), w])
        self.spacing = ib_vector(row.get("spacing", [1, 1, 1]), "Pixel spacing")
        ib_require(np.all(self.spacing > 0), "Pixel sizes must be positive.")

    def axis(self, name):
        if len(name) == 1 and name in "xyzuvw":
            return np.eye(3)["xyz".index(name)] if name in "xyz" else self.axes["uvw".index(name)]
        raise IBInputError(f"Invalid component {name!r}. Use x, y, z or calibrated u, v, w.")

    def position(self, row, study, end="", prefix=""):
        mesh = study.mesh
        px = any(k+end in row for k in "ijk")
        xyz = any(k+end in row for k in "xyz")
        node = "point" in row and not end
        ib_require(sum((px, xyz, node)) <= 1, f"{prefix} use only one position convention.")
        if node:
            num = ib_number(row["point"], prefix+" point")
            ib_require(num.is_integer() and 0 <= num < mesh.n, f"{prefix} invalid zero-based point number.")
            return mesh.x[int(num)]
        if not (px or xyz):
            return None
        keys = "ijk" if px else "xyz"
        required = 2 if px else mesh.d
        ib_require(all(k+end in row for k in keys[:required]),
                   f"{prefix} requires {', '.join(k+end for k in keys[:required])}.")
        v = ib_vector([row.get(k+end, 0.) for k in keys], prefix+" coordinates")
        if px:
            ib_require(row.get("frame", "world") != "world",
                       f"{prefix} select an image frame for pixel or voxel coordinates.")
            ib_require(row.get("coord_unit", "").lower() in ("", "voxel", "pixel", "px"),
                       f"{prefix} i,j,k are pixel or voxel indices. Use x,y,z for physical coordinates.")
            return self.origin + (v*self.spacing) @ self.axes
        return v*study.units.factor("length", row.get("coord_unit", ""))


def ib_observation_rows(study, channels):
    """Flatten long or sparse wide rows. No implicit replacement of missing components with zero."""
    result = []
    skipped = 0
    names = set()
    for channel in channels:
        label = ib_name(channel["name"], "Data channel")
        ib_require(label not in names, f"Use unique data channel names. Repeated {label}.")
        names.add(label)
        defaults = {k: v for k, v in channel.items() if k in _IB_META}
        overrides = {a+k for k in _IB_COLUMNS for a in ("sigma_", "unit_", "weight_")}
        supplied = {k for row in channel["rows"] for k in row if k in _IB_COLUMNS}
        for line, record in enumerate(channel["rows"], 1):
            prefix = f"{label} record {line}"
            if not ib_yes(record.get("enabled", ""), prefix):
                skipped += 1
                continue
            r = dict(defaults, **record)
            unknown = set(record)-_IB_COORD-_IB_META-set(_IB_COLUMNS)
            unknown -= overrides
            for key in overrides.intersection(record):
                ib_require("value" not in record and key.split("_", 1)[1] in supplied,
                           f"{prefix} {key} needs a matching wide measurement column. "
                           "Use sigma, unit and weight for long value records.")
            ib_require(not unknown, f"{prefix} unrecognized column {sorted(unknown)}. "
                       "Map your headers or explicitly exclude unrelated columns.")
            case_name = str(r.get("case", "")).strip()
            ib_require(case_name in study.by_name, f"{prefix} unknown case {case_name!r}.")
            case = study.by_name[case_name]
            role = r.get("role", "inherit")
            if role == "inherit":
                role = case.role
            ib_require(role in ("fit", "check") and (role == "check" or case.role == "fit"),
                       f"{prefix} held-out cases cannot contain training data.")
            frame_name = r.get("frame", "world")
            ib_require(frame_name in study.frames, f"{prefix} unknown frame {frame_name!r}.")
            frame = study.frames[frame_name]
            pos = frame.position(r, study, prefix=prefix)
            end = frame.position(r, study, "2", prefix)
            wide = [k for k in record if k in _IB_COLUMNS]
            ib_require(bool(wide) != ("value" in r), f"{prefix} use either a value column or named components.")
            for col in (wide or ["value"]):
                kind, comp = _IB_COLUMNS[col] if wide else (r.get("kind", ""), r.get("component", ""))
                if kind == "strain":
                    kind = r.get("kind", "green")
                    ib_require(kind.removeprefix("image_") in _IB_TENSOR,
                               f"{prefix} choose a strain measure for the strain columns.")
                kind, comp = str(kind).lower(), str(comp).strip().lower()
                ib_require(kind in _IB_OBS_KIND and kind not in ("traction","tracked","nodal","indentation"),
                           f"{prefix} unknown measurement {kind}.")
                if kind not in _IB_VECTORS and kind.removeprefix("image_") not in (*_IB_TENSOR, "engineering", "stretch"):
                    comp = ""
                coord = r.get("scope", "auto")
                region = r.get("region", "all").strip().lower() or "all"
                if coord == "auto":
                    if pos is not None:
                        coord = "point"
                    elif kind in ("force", "moment", "contact_pressure", "nominal_stress", "cavity_volume",
                                  "area", "area_change", "area_ratio") or region in (
                                  "xmin", "xmax", "ymin", "ymax", "zmin", "zmax", "skin") or region.startswith(("tag:", "surface:")):
                        coord = "surface"
                    else:
                        coord = "volume"
                ib_require(coord in ("point", "surface", "volume") and (pos is not None) == (coord == "point"),
                           f"{prefix} sample coordinates and measurement scope disagree.")
                ib_require((kind in _IB_GAUGES) == (end is not None) and (end is None or pos is not None),
                           f"{prefix} gauge measurements require both endpoints. Other measurements use one or none.")
                if coord == "point":
                    ib_require(kind not in (*_IB_TOTALS, "pressure"),
                               f"{prefix} {kind} needs a region, not sample coordinates.")
                    ib_require(region in ("all", "point"), f"{prefix} use region all for explicit point samples.")
                if kind in ("volume", "volume_change", "volume_ratio"):
                    ib_require(coord == "volume", f"{prefix} requires a solid region.")
                if kind in ("force", "moment", "nominal_stress", "contact_pressure", "area",
                            "area_change", "area_ratio", "cavity_volume"):
                    ib_require(coord == "surface" and region != "all",
                               f"{prefix} choose a specific surface, such as xmax or tag:3.")
                if kind == "probe_force":
                    ib_require(case.probe is not None, f"{prefix} probe force needs a spherical indentation case.")
                    ib_require(region in ("all", case.region) and r.get("scope", "auto") in ("auto", "surface"),
                               f"{prefix} use the loaded surface or all for the probe force.")
                    region, coord = case.region, "surface"
                    comp = comp or "axial"
                if kind == "pressure":
                    ib_require(case.kind == "pressure" and case.name+".load" in study.parameters.active,
                               f"{prefix} a gauge pressure target needs an unknown pressure load. "
                               "Use known pressure as the experiment input, or measure grip pressure instead.")
                    ib_require(region in ("all", case.region), f"{prefix} gauge is not on the pressure boundary.")
                    ib_require(r.get("scope", "auto") in ("auto","surface"),
                               f"{prefix} gauge pressure refers to the loaded surface.")
                    region, coord = case.region, "surface"
                metric = _IB_OBS_KIND[kind]
                unit = str(r.get("unit_"+col, r.get("unit", "model")))
                if unit.lower() in ("pixel", "px", "voxel"):
                    ib_require(kind == "displacement" and comp in ("u", "v", "w") and frame_name != "world",
                               f"{prefix} pixel displacements require du, dv or dw and an image frame.")
                    factor = frame.spacing["uvw".index(comp)]
                else:
                    factor = study.units.factor(metric, unit)
                value = ib_number(r[col], prefix+" "+col)*factor
                sd = ib_number(r.get("sigma_"+col, r.get("sigma", 1.)), prefix+" uncertainty", positive=True)*factor
                ib_require(math.isfinite(sd) and sd > 0 and math.isfinite(value),
                           f"{prefix} invalid value or uncertainty after unit conversion.")
                weight = ib_number(r.get("weight_"+col, r.get("weight", 1.)), prefix+" weight", positive=True)
                rho = ib_number(r.get("rho", 0.), prefix+" correlation")
                ib_require(0 <= rho < 1., f"{prefix} use a within-group correlation in [0,1).")
                shear = r.get("shear", "tensor")
                ib_require(shear in ("tensor", "engineering"), f"{prefix} unknown shear convention.")
                result.append(dict(channel=label, index=line, sample=str(r.get("id", line)), role=role,
                                   case=case_name, component=comp, kind=kind, region=region,
                                   scope=coord, frame=frame_name, shear=shear, weight=weight, sigma=sd,
                                   group=str(r.get("group", "")).strip(), rho=rho,
                                   unit=study.units.labels[metric], observed=float(value),
                                   pos=None if pos is None else pos.tolist(),
                                   end=None if end is None else end.tolist()))
    return result, skipped


def ib_strain(f, measure):
    """Tensor shear. For logarithmic strain return log(U) in the reference frame."""
    eye = np.eye(f.shape[2])
    if measure == "small":
        return .5*(f+f.swapaxes(-2, -1))-eye
    if measure == "almansi":
        return .5*(eye-np.linalg.inv(f@f.swapaxes(-2, -1)))
    c = f.swapaxes(-2, -1) @ f
    if measure == "green":
        return .5*(c-eye)
    eig, rot = np.linalg.eigh(c)
    if np.any(eig <= 0):
        raise IBSolveError("Singular stretch in a logarithmic strain observation.")
    return (rot*(.5*np.log(eig))[:, None, :])@rot.swapaxes(-2, -1)


def ib_enclosed(mesh, faces, points):
    y = points[faces]-points[faces[0, 0]]
    if mesh.d == 3:
        return abs(float(np.einsum("ij,ij->", y[:, 0], np.cross(y[:, 1], y[:, 2]))))/6
    return abs(float((y[:, 0, 0]*y[:, 1, 1] - y[:, 0, 1]*y[:, 1, 0]).sum())) * mesh.thickness/2


def ib_closed(mesh, faces):
    edges = faces.reshape(-1, 1) if mesh.d == 2 else faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, labels = ib_facet_components(edges, len(faces), mesh.d, closed=True)
    ib_require(np.all(labels == labels[0]), "Select one closed cavity surface. Separate inner and outer walls by tag.")
    ib_require(ib_enclosed(mesh, faces, mesh.x) > 0, "Enclosed region has zero reference volume.")


class IBSensor:
    """Vectorized observation operator shared across matching rows and load cases."""
    def __init__(self, study, rows):
        self.rows = rows
        self.mesh = m = study.mesh
        self.units = study.units
        r = rows[0]
        k = self.kind = r["kind"]
        self.surface = r["scope"] == "surface"
        self.point = r["scope"] == "point"
        self.frame = fr = study.frames[r["frame"]]
        self.comp = comp = r["component"]
        self.case = study.by_name[r["case"]]
        self.engineering_shear = r["shear"] == "engineering"
        self.image = k.startswith("image_")
        self.measure = measure = k.removeprefix("image_")
        self.polar = bool(comp) and all(c in "rta" for c in comp)
        if self.polar:
            ib_require(m.d == 3 and not self.image and
                       ((len(comp) == 2 and measure in _IB_TENSOR) or
                        (len(comp) == 1 and k in ("displacement", "stretch", "engineering"))),
                       "Cylindrical directions require 3D displacement, strain or stretch.")
        self.ids = np.empty(0, dtype=int)
        self.multiple = 0
        if k == "pressure":
            return
        if k == "probe_force":
            ib_require(comp in ("axial", "x", "y", "z", "u", "v", "w", "norm"),
                       "Select axial compression or a signed component of force on the probe.")
            self.axis = (self.case.probe.axis if comp == "axial" else
                         None if comp == "norm" else fr.axis(comp))
            return
        if self.image:
            ib_require(r["frame"] != "world", "Projected image strain needs a calibrated image frame.")
            ib_require(m.d == 3 or np.max(abs(fr.axes[:2, 2])) < 1e-8,
                       "The image plane must coincide with a 2D model's XY plane.")
        if not self.polar and (k in _IB_VECTORS or measure in ("engineering", "stretch")):
            self.axis = None if comp == "norm" and k in _IB_VECTORS else fr.axis(comp)
            if self.image:
                ib_require(comp in ("u", "v"), "Image engineering strain is along U or V.")
            if m.d == 2 and self.axis is not None:
                ib_require(abs(self.axis[2]) < 1e-9 if k != "moment" else abs(self.axis[2]) > .999999,
                           "Use in-plane measurements or an out-of-plane moment for a 2D model.")
        if not self.polar and measure in _IB_TENSOR and comp not in ("min", "max"):
            ib_require(len(comp) == 2, f"Choose a strain component such as xx or uv for {k}.")
            a, b = [fr.axis(c) for c in comp]
            if self.image:
                ib_require(all(t in "uv" for t in comp), "Projected image strains use uu, uv or vv.")
                a, b = (np.eye(2)["uv".index(c)] for c in comp)
            elif m.d == 2:
                ib_require(abs(a[2])+abs(b[2]) < 1e-9, "Select in-plane strain directions in 2D.")
            ib_require((comp[0] in "xyz") == (comp[1] in "xyz"), "Keep both strain axes in the same frame.")
            self.left, self.right = a, b
        if self.point:
            hits = [study.located[tuple(q["pos"])] for q in rows]
            self.multiple = sum(len(h) > 1 for h in hits)
            self.nodes = m.c[[h[0][0] for h in hits]]
            self.bary = np.array([h[0][1] for h in hits])
            if k in _IB_GAUGES:
                second = [study.located[tuple(q["end"])] for q in rows]
                self.endnodes = m.c[[h[0][0] for h in second]]
                self.endbary = np.array([h[0][1] for h in second])
                self.lengths = np.linalg.norm(np.array([q["end"] for q in rows]) -
                                              np.array([q["pos"] for q in rows]), axis=1)
                ib_require(np.all(self.lengths > m.tol), "Gauge endpoints must be distinct.")
            self.ids = np.array([i for group in hits for i, _ in group])
            self.bins = np.repeat(np.arange(len(rows)), [len(h) for h in hits])
            v = m.vol[self.ids]
            self.weights = v/np.bincount(self.bins, v)[self.bins]
        elif self.surface:
            ix = self.facets = m.select(r["region"], True)
            self.nodes = m.facets[ix]
            self.ids = m.owner[ix]
            self.weights = m.area[ix]/m.area[ix].sum()
            self.unique = np.unique(self.nodes)
            if k == "cavity_volume":
                ib_closed(m, self.nodes)
            if k in ("moment", "force", "contact_pressure", "nominal_stress"):
                mask = self.case.controlled[self.unique, :m.d]
                ib_require(mask.any(axis=1).all(),
                           f"{r['channel']} needs a supported or displacement-controlled grip. "
                           "A prescribed traction is an input, not a reaction measurement.")
                if k in ("force", "nominal_stress") and self.axis is not None:
                    ib_require(np.all(mask[:, abs(self.axis[:m.d]) > 1.e-10]),
                               "The requested reaction component is free on part of this grip.")
                if k == "contact_pressure":
                    ib_require(mask.all() and np.linalg.norm(m.normals[ix].sum(axis=0)) >= .99999*m.area[ix].sum(),
                               "Mean compressive grip pressure needs a flat, fully constrained grip.")
        else:
            self.ids = m.select(r["region"])
            self.nodes = m.c[self.ids]
            self.weights = m.vol[self.ids]/m.vol[self.ids].sum()
        if self.polar:
            pos = (np.array([q["pos"] for q in rows]) if self.point else m.x[self.nodes].mean(axis=1))
            axial = fr.axes[2]
            axes = dict(a=np.broadcast_to(axial, pos.shape))
            if "r" in comp or "t" in comp:
                dr = pos - fr.origin
                radial = ib_unit(dr - (dr @ axial)[:, None]*axial, "radius at a cylindrical measurement")
                axes.update(t=np.cross(axial, radial), r=radial)
            self.polar_axes = [axes[c] for c in comp]

    def imposed_motion(self):
        """Which displacement readings can actually change with the fitted grip amplitude?"""
        primary = self.case.parts[0]
        velocity = np.zeros_like(self.mesh.x)
        velocity[primary["nodes"]] = (primary["field"] if primary["kind"] == "tracked"
                                      else primary["direction"])
        local = velocity[self.nodes]
        v = (np.einsum("ij,ijk->ik", self.bary, local) if self.point else local.mean(axis=1))
        if self.polar:
            response = (self.polar_axes[0]*v).sum(axis=1)
            if not self.point:
                response = self.weights @ response
        else:
            response = self._vector(v if self.point else self.weights @ v)
        return abs(response) > 1.e-12 * max(float(np.max(abs(velocity))), np.finfo(float).tiny)

    def _polar(self, state):
        if self.kind == "displacement":
            vec = (np.einsum("ij,ijk->ik", self.bary, state["u"][self.nodes]) if self.point
                   else state["u"][self.nodes].mean(axis=1))
            values = (self.polar_axes[0]*vec).sum(axis=1)
            return values if self.point else np.full(len(self.rows), self.weights @ values)
        f = state["F"][self.ids]
        axes = [a[self.bins] if self.point else a for a in self.polar_axes]
        if self.measure in ("stretch", "engineering"):
            values = np.linalg.norm(np.einsum("ijk,ik->ij", f, axes[0]), axis=1)
            if self.measure == "engineering":
                values -= 1.
        else:
            values = np.einsum("ij,ijk,ik->i", axes[0], ib_strain(f, self.measure), axes[1])
            if self.engineering_shear and self.comp[0] != self.comp[1]:
                values *= 2.
        if self.point:
            return np.bincount(self.bins, self.weights*values, minlength=len(self.rows))
        return np.full(len(self.rows), self.weights @ values)

    def _resolve(self, values):
        if self.point:
            return np.bincount(self.bins, self.weights*values[self.ids], minlength=len(self.rows))
        return np.full(len(self.rows), self.weights @ values[self.ids])

    def _vector(self, v):
        return np.linalg.norm(v, axis=-1) if self.axis is None else v @ self.axis

    def _cell_value(self, state, cache):
        k, comp, m = self.measure, self.comp, self.mesh
        if k == "jacobian":
            return state["jacobian"]
        f = state["F"]
        frame_key = self.rows[0]["frame"] if self.image else None
        if self.image:
            if ("projected", frame_key) not in cache:
                p = self.frame.axes[:2]
                projected = p @ f @ p.T
                # Regions outside this view can be edge-on. Keep the invalid mask separate so
                # a later sensor on the same frame still rejects any such cell that it measures.
                invalid = np.linalg.det(projected) <= 0.
                projected[invalid] = np.eye(2)
                cache["projected", frame_key] = projected, invalid
            f, invalid = cache["projected", frame_key]
            if np.any(invalid[self.ids]):
                raise IBSolveError("A tracked plane has folded in projection. Check the camera and load.")
        if k in ("engineering", "stretch"):
            a = self.frame.axes[:2] @ self.axis if self.image else self.axis
            return np.linalg.norm(f @ a, axis=1) - (1 if k == "engineering" else 0)
        if (k, frame_key) not in cache:
            cache[k, frame_key] = ib_strain(f, k)
        e = cache[k, frame_key]
        if comp in ("min", "max"):
            d = 2 if self.image else m.d
            return np.linalg.eigvalsh(e[:, :d, :d])[:, 0 if comp == "min" else -1]
        return (self.left @ e @ self.right)*(2 if self.engineering_shear and comp[0] != comp[1] else 1)

    def predict(self, state, cache):
        k, m = self.kind, self.mesh
        count = len(self.rows)
        if self.polar:
            return self._polar(state)
        if k == "probe_force":
            return np.full(count, self._vector(state["probe_force"]))
        if k == "pressure":
            return np.full(count, state["amplitude"])
        if k in ("position", "displacement"):
            p = state["u"] if k == "displacement" else m.x+state["u"]
            if k == "position" and self.comp in ("u", "v", "w"):
                p = p-self.frame.origin
            if self.point:
                return self._vector(np.einsum("ij,ijk->ik", self.bary, p[self.nodes]))
            # Average the vector first. Magnitude is the magnitude of that resultant mean.
            return np.full(count, self._vector(self.weights @ p[self.nodes].mean(axis=1)))
        if k in _IB_GAUGES:
            y = m.x+state["u"]
            a = np.einsum("ij,ijk->ik", self.bary, y[self.nodes])
            b = np.einsum("ij,ijk->ik", self.endbary, y[self.endnodes])
            length = np.linalg.norm(b-a, axis=1)
            return length if k == "distance" else (
                length-self.lengths if k == "extension" else length/self.lengths-1)
        if k in ("force", "nominal_stress", "contact_pressure", "moment"):
            nodal = state["reaction"][self.unique]
            resultant = nodal.sum(axis=0)
            if k == "contact_pressure":
                area = ib_normals(m.x+state["u"], self.nodes, m.d).sum(axis=0)*m.thickness
                value = -(resultant@area) / (area@area*self.units.force)
            elif k == "moment":
                arm = m.x[self.unique]+state["u"][self.unique]-self.frame.origin
                value = self._vector(np.cross(arm, nodal).sum(axis=0))
            else:
                value = self._vector(resultant)
                if k == "nominal_stress":
                    value /= m.area[self.facets].sum()*self.units.force
            return np.full(count, value)
        if k == "cavity_volume":
            return np.full(count, ib_enclosed(m, self.nodes, m.x+state["u"]))
        if k in ("volume", "volume_change", "volume_ratio", "area", "area_change", "area_ratio"):
            if k.startswith("area"):
                ref = m.area[self.facets].sum()
                current = np.linalg.norm(ib_normals(m.x+state["u"], self.nodes, m.d), axis=1).sum()*m.thickness
            else:
                ref = m.vol[self.ids].sum()
                current = m.vol[self.ids] @ state["jacobian"][self.ids]
            return np.full(count, current-ref if k.endswith("change") else
                           (current/ref if k.endswith("ratio") else current))
        return self._resolve(self._cell_value(state, cache))
