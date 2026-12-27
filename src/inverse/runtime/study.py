"""Prepare one immutable experimental design before creating any solver output."""
class IBNoise:
    """Disjoint equicorrelated groups. Apply the symmetric square root or its inverse in linear memory."""
    def __init__(self, rows):
        self.count = len(rows)
        self.blocks = []
        if not any(r["rho"] for r in rows):
            return
        groups = {}
        for i, row in enumerate(rows):
            key = tuple(row[k] for k in ("case", "channel", "kind", "component", "frame", "group"))
            groups.setdefault(key, []).append(i)
        for key, ix in groups.items():
            rho = rows[ix[0]]["rho"]
            ib_require(all(rows[i]["rho"] == rho for i in ix),
                       f"Use the same shared error ρ throughout {key[1]} group {key[-1]!r} or split the group.")
            if rho and len(ix) > 1:
                self.blocks.append((np.asarray(ix), math.sqrt(1-rho), math.sqrt(1+(len(ix)-1)*rho)))

    def transform(self, z, inverse=False):
        if not self.blocks:
            return z
        result = np.array(z, dtype=float, copy=True)
        for ix, spread, common in self.blocks:
            v = result[ix]
            mu = v.mean(axis=0)
            result[ix] = (v-mu)*spread+mu*common if inverse else (v-mu)/spread+mu/common
        return result

    def draw(self, rng):
        return self.transform(rng.standard_normal(self.count), inverse=True)


class IBStudy:
    def __init__(self, spec, arrays):
        ib_require(spec.get("schema") == 1, "Unrecognized inverse study format.")
        self.spec = spec
        self.units = IBUnits(spec.get("units", {}))
        self.mesh = IBMesh(arrays, spec.get("regions", []), self.units.thickness)
        self.materials = IBMaterials(self.mesh, spec["materials"])
        self.cases = [IBCase(c, self.mesh, self.units) for c in spec["cases"]]
        self.by_name = {c.name: c for c in self.cases}
        ib_require(self.cases and len(self.cases) == len(self.by_name),
                   "Use one unique name per experiment or sampled load step.")
        if self.materials.layers[0][1] == "linear":
            ib_require(not any(c.follow for c in self.cases),
                       "Use a nonlinear law for follower pressure. A fixed-direction traction works with linear elasticity.")
        self.settings = dict(mode="fit", loss="soft_l1", threshold=2., balance="channel", starts=1,
                             iterations=16, seed=17, fd=.0005, tolerance=1.e-5, timeout=180.,
                             limit=600, equilibrium=1.e-5, threads=1, profile=0, steps=7, noise_runs=0, load_steps=1)
        self.settings.update(spec.get("settings", {}))
        o = self.settings
        ib_require(o.get("refine", "off") in ("off", "split", "tube"), "Unknown refinement method.")
        if o.get("refine") == "tube":
            ib_require("tube" in spec and not any("point" in r for ch in spec["channels"] for r in ch["rows"]),
                       "A rebuilt tube requires the procedural wall and spatial samples rather than mesh node IDs.")
            ib_require(not any(p["field"] is not None for c in self.cases for p in c.parts)
                       and not any(r.get("orientation") == "field" for r in spec["materials"]),
                       "Choose Subdivide Elements to preserve nodal readings or per-element fibers.")
            ib_require(all(spec["tube"][k] <= v for k, v in (("layers", 12), ("rings", 48), ("sectors", 128))),
                       "Reduce the number of tube cells before doubling the resolution.")
        if o.get("refine", "off") != "off":
            ib_require(any(c["rows"] for c in spec["channels"]), "A mesh check requires response measurements.")
        ib_require(o["mode"] in ("fit", "forward", "sensitivity") and
                   o["loss"] in ("quadratic", "soft_l1", "huber") and o["balance"] in ("channel", "sample"),
                   "Unknown fit mode, loss or weighting option.")
        for name in ("threshold", "fd", "tolerance", "timeout", "equilibrium"):
            o[name] = ib_number(o[name], name, positive=True)
        for name, lo, hi in (("starts", 1, 1000), ("iterations", 1, 10000), ("limit", 1, 10000000),
                             ("seed", 0, 2**32-1), ("threads", 1, 64), ("profile", 0, 1000), ("steps", 3, 101),
                             ("noise_runs", 0, 10000), ("load_steps", 1, 128)):
            val = ib_number(o[name], name)
            ib_require(val.is_integer() and lo <= val <= hi, f"{name} must be between {lo} and {hi}.")
            o[name] = int(val)
        ib_require(1e-8 <= o["fd"] <= .1 and o["equilibrium"] <= .01, "Check finite difference and force tolerances.")
        checks = {"off": (), "all": ("resolution", "distance", "stiffness", "increments"),
                  **{k: (k,) for k in ("resolution", "distance", "stiffness", "increments")}}
        choice = o.get("probe_check", "off")
        ib_require(choice in checks, "Unknown probe sensitivity option.")
        self.probe_checks = checks[choice]
        if self.probe_checks:
            ib_require(any(c.probe for c in self.cases), "Probe checks need an indentation case. Turn them off on Solver.")
            ib_require("resolution" not in self.probe_checks or all(not c.probe or c.probe.segments <= 24
                       for c in self.cases), "Use at most 24 probe subdivisions for the doubled resolution check.")
            ib_require("increments" not in self.probe_checks or o["load_steps"] <= 64,
                       "Use at most 64 load increments for the doubled increment check.")
        if any(c.probe for c in self.cases):
            ib_require(o["load_steps"] > 1, "Spherical indentation requires a ramp. "
                       "Set Load Increments on Solver to at least 2.")
        self.parameters = IBParameters(self, spec.get("variables", []), spec.get("links", []))
        ib_require(o["mode"] == "forward" or self.parameters.count > 0, "Add a variable to fit or check sensitivity.")
        if o.get("angle_check"):
            ib_require(len(self.materials.layers) == 1 and self.materials.layers[0][2]
                       and self.materials.layers[0][1] in ("hgo", "goh") and any(ch["rows"] for ch in spec["channels"]),
                       "Check Complementary Angle needs one material with paired fibers and measured responses. "
                       "Turn it off on Fit for other studies.")
        if o["mode"] != "fit":
            o["noise_runs"] = o["profile"] = 0
        ib_require(o["profile"] <= self.parameters.count, "Profile variable number exceeds the variable count.")
        self.frames = {"world": IBFrame({})}
        for frame in spec.get("frames", []):
            name = ib_name(frame["name"], "Frame")
            ib_require(name not in self.frames, f"Repeated frame {name}.")
            self.frames[name] = IBFrame(frame)
        self.warnings = []
        self.rows, skipped = ib_observation_rows(self, spec["channels"])
        ib_require(self.rows or o["mode"] == "forward", "Supply at least one measured response.")
        points = dict.fromkeys(tuple(row[k]) for row in self.rows for k in ("pos", "end") if row[k] is not None)
        self.located = dict(zip(points, self.mesh.locate(list(points)))) if points else {}
        groups, by_channel = {}, {}
        for i, row in enumerate(self.rows):
            key = tuple(row[k] for k in ("case", "role", "kind", "component", "region", "frame", "scope", "shear", "channel"))
            groups.setdefault(key, []).append(i)
            group = (row["case"], row["role"], row["channel"])
            by_channel[group] = by_channel.get(group, 0)+1
        self.operators = {c.name: [] for c in self.cases}
        ambiguous = 0
        for key, indices in groups.items():
            rows = [self.rows[i] for i in indices]
            r = rows[0]
            op = IBSensor(self, rows)
            if op.kind.removeprefix("image_") in (*_IB_TENSOR, "stretch", "engineering", "jacobian"):
                ambiguous += op.multiple
            self.operators[key[0]].append((key[1], np.array(indices), op))
            if r["role"] == "fit" and op.kind in ("displacement", "position"):
                locked = op.case.controlled[op.nodes]
                if op.polar:
                    axes = (abs(op.polar_axes[0]) > 1.e-10)[:, None, :]
                else:
                    axes = np.ones(3, bool) if op.axis is None else abs(op.axis)>1.e-10
                prescribed = np.all(locked | ~axes, axis=2)
                if op.point:
                    prescribed |= abs(op.bary) < 1.e-10
                moving = op.case.kind in ("displacement", "tracked") and op.case.name+".load" in self.parameters.active
                prescribed = prescribed.all(axis=1) if op.point else np.asarray(prescribed.all())
                if moving:
                    prescribed = prescribed & ~op.imposed_motion()
                if np.all(prescribed):
                    ib_require(o["mode"] == "forward", f"{r['channel']} measures prescribed coordinates. "
                               "Use a reaction, an interior displacement or a free component for fitting.")
                elif op.point and np.any(prescribed):
                    self.warnings.append(f"{int(prescribed.sum())} {r['channel']} {op.comp} values "
                                         "are prescribed. They cannot identify the material.")
        self.fit = np.array([r["role"] == "fit" for r in self.rows], dtype=bool)
        self.noise = IBNoise([r for r in self.rows if r["role"] == "fit"])
        if not self.noise.blocks and any(r["rho"] > 0 and r["role"] == "fit" for r in self.rows):
            self.warnings.append("Shared error was selected but no group contains two matching fitted readings.")
        self.training = [c for c in self.cases if any(k == "fit" for k, ix, op in self.operators[c.name])]
        ib_require(self.training or o["mode"] == "forward", "Need observations designated Fit.")
        if o["mode"] == "sensitivity":
            q = self.parameters.start
            sides = np.count_nonzero(np.minimum(q, 1-q) >= .99*o["fd"])
            needed = (1 + self.parameters.count + sides)*len(self.training)
            ib_require(o["limit"] >= needed, f"Increase the solve budget to at least {needed} for sensitivity.")
        self.y = np.array([r["observed"] for r in self.rows])
        self.sd = np.array([r["sigma"] for r in self.rows])
        self.weights = np.array([self.by_name[r["case"]].weight*r["weight"]/
                                 (by_channel[r["case"], r["role"], r["channel"]] if o["balance"] == "channel" else 1.)
                                 for r in self.rows])
        ib_require(np.all(np.isfinite(self.y)) and np.all(np.isfinite(self.sd)) and
                   np.all(np.isfinite(self.weights)) and np.all(self.weights > 0), "Invalid data or weighting scale.")
        if ambiguous:
            self.warnings.append(f"{ambiguous} strain or stretch samples lie on element interfaces. "
                                 "Adjacent element values are weighted by reference volume.")
        if skipped:
            self.warnings.append(f"{skipped} disabled samples were excluded.")
        if o["mode"] != "forward" and self.fit.sum() < self.parameters.count:
            self.warnings.append("Fewer observations than unknowns. The data cannot constrain all parameters.")
        if o["mode"] != "forward" and not any(c.role == "check" for c in self.cases):
            self.warnings.append("No independent load is held out. Reserve a case to test prediction.")
        if any(c.probe for c in self.cases):
            self.warnings.append("Depth starts at geometric touch. Frictionless IPC can engage up to one contact "
                                 "distance earlier. Check the tissue mesh, probe resolution and contact settings.")
            if any(c.probe and c.probe.error >= c.probe.dhat for c in self.cases):
                self.warnings.append("The maximum faceting error reaches the contact distance. Increase probe resolution.")
        if any(c.follow for c in self.cases):
            self.warnings.append("Positive pressure compresses the solid. Follower loads use residual backtracking.")
        if any(r["kind"].endswith("small") for r in self.rows):
            self.warnings.append("Small strain is sensitive to rigid rotation.")
        if self.mesh.d == 2:
            self.warnings.append("Planar PolyFEM law, fixed thickness. 2D images of a solid may need a 3D model.")
        if any(m[3].get("nu", .3) >= .47 for m in self.materials.layers):
            self.warnings.append("Near-incompressibility can lock first-order elements. Check a refined discretization.")
        for c in self.cases:
            if c not in self.training and c.role == "fit" and o["mode"] != "forward":
                self.warnings.append(f"{c.name} contributes no training responses. It will only run in the final replay.")
        for name in self.parameters.active:
            if name.endswith(".load"):
                ib_require(self.by_name[name[:-5]] in self.training,
                           "Cannot estimate a load solely from validation observations.")

    def predictions(self, case, state, out, fit_only):
        cache = {}
        for role, ids, op in self.operators[case.name]:
            if not fit_only or role == "fit":
                values = op.predict(state, cache)
                if not np.isfinite(values).all():
                    raise IBSolveError(f"{case.name} has non-finite {op.kind} predictions.")
                out[ids] = values

    def summary(self):
        m = self.mesh
        lines = [f"{m.d}D  •  {m.n:,} nodes  •  {len(m.c):,} elements  •  {len(self.cases)} cases",
                 " / ".join(self.units.labels[k] for k in ("length", "force", "stress")),
                 f"{self.parameters.count} unknowns  •  {int(self.fit.sum()):,} fitted values  •  "
                 f"{int((~self.fit).sum()):,} checked values"]
        for i, (name, law, pair, data) in enumerate(self.materials.layers, 1):
            lines.append(f"{name}   {law}   {np.sum(self.materials.tags == i):,} elements")
        for case in self.cases[:20]:
            lines.append(f"{case.name}   {case.role}   {case.kind} {case.amplitude:g}   " +
                         " / ".join(f"{p['region']} ({len(p['ix'])} facets)" for p in case.parts))
            if case.probe:
                p = case.probe
                lines.append(f"    Sphere R {p.radius:g}   •   {p.formulation} IPC   •   travel {case.amplitude+p.gap:g}   •   "
                             f"contact distance {p.dhat:g}   •   faceting ≤ {p.error:.4g}")
        if len(self.cases) > 20:
            lines.append(f"and {len(self.cases)-20} more cases")
        if self.settings["load_steps"] > 1:
            lines.append(f"{self.settings['load_steps']} quasistatic increments per call. Only final states enter the data fit.")
        if self.probe_checks:
            lines.append("Probe checks at fixed parameters   •   "+", ".join(self.probe_checks))
        if self.settings.get("angle_check"):
            lines.append("Replay the complementary fiber angle after freezing the model.")
        if self.noise.blocks:
            lines.append(f"{len(self.noise.blocks)} correlated training groups")
        if self.settings["noise_runs"]:
            lines.append(f"{self.settings['noise_runs']} requested noise refits within the search budget")
        if self.parameters.count:
            title = "Specified" if self.settings["mode"] == "forward" else "Varying"
            lines.append(title+"   " + ", ".join(self.parameters.names))
        if self.settings.get("refine", "off") != "off":
            lines.append(f"Mesh check   {len(m.c)*2**m.d:,} elements after fitting")
        lines.extend("• "+w for w in self.warnings)
        return "\n".join(lines)
