"""Portable analysis with consistent units. No observer values enter the held-out simulations."""
_IB_GROUP_FIELDS = ("role", "case", "channel", "kind", "component", "region", "unit", "scope", "frame", "shear")


def ib_summary_rows(study, predicted, initial):
    records, groups = [], {}
    for i, r in enumerate(study.rows):
        row = {k: v for k, v in r.items() if k not in ("end", "pos")}
        for k in "xyz":
            row[k] = r["pos"]["xyz".index(k)] if r["pos"] else ""
            row[k+"2"] = r["end"]["xyz".index(k)] if r["end"] else ""
        err = float(predicted[i]-study.y[i])
        row.update(starting=float(initial[i]) if np.isfinite(initial[i]) else None,
                   predicted=float(predicted[i]), error=err, standardized_error=err/r["sigma"],
                   effective_weight=float(study.weights[i]))
        records.append(row)
        key = tuple(r[x] for x in _IB_GROUP_FIELDS)
        groups.setdefault(key, []).append(i)
    summary = []
    for key, indices in groups.items():
        x, y = predicted[indices], study.y[indices]
        d = x-y
        base = initial[indices]-y
        rms = lambda v: float(np.linalg.norm(v)/math.sqrt(len(v)))
        summary.append(dict(zip(_IB_GROUP_FIELDS, key), n=len(x), rms=rms(d),
                            bias=float(d.mean()), max_abs=float(abs(d).max()),
                            normalized_rms=rms(d/study.sd[indices]),
                            initial_rms=rms(base) if np.isfinite(base).all() else None,
                            relative_l2=float(np.linalg.norm(d)/np.linalg.norm(y)) if np.linalg.norm(y)>1e-15 else None))
    return records, summary


def ib_report_model(study, state, case, models, ids, predictions):
    """Lightweight reference + vector data for the offline report, bounded independently of output VTUs."""
    m = study.mesh
    faces = m.facets if m.d == 3 else m.c
    if len(faces) > 30000:
        return None
    nodes, inv = np.unique(faces, return_inverse=True)
    def compact(v):
        return np.asarray(v).round(9).tolist()
    fibers = []
    if m.d == 3:
        for model in models:
            v = model[m.owner]
            y = np.einsum("ijk,ik->ij", state["F"][m.owner], v)
            fibers.append([compact(v), compact(y-v)])
    markers = {}
    for i in ids:
        row = study.rows[i]
        for point in (row["pos"],row["end"]):
            if point is None:
                continue
            z = (predictions[i]-row["observed"])/row["sigma"]
            key = tuple(point)
            if key not in markers or abs(z) > abs(markers[key][0]):
                markers[key] = (float(z),row)
    points = []
    # Keep the most discrepant markers if a dense tracking cloud exceeds the interactive budget.
    for point,(z,row) in sorted(markers.items(),key=lambda item: -abs(item[1][0]))[:3000]:
        e,b = study.located[point][0]
        points.append([list(point),compact(b@state["u"][m.c[e]]),z,row["channel"],row["sample"],
                       row["kind"],row["component"],row["role"]])
    probe = None
    if case.probe:
        frames = []
        for j, u, force in state.get("preview_path", []):
            f = m.gradients(u)[m.owner]
            directions = [compact(np.einsum("ijk,ik->ij", f, model[m.owner])) for model in models]
            frames.append(dict(index=j, u=compact(u[nodes]), fibers=directions,
                               loads=compact(np.linalg.norm(force[nodes], axis=1))))
        probe = dict(x=compact(case.probe.points), triangles=case.probe.faces.tolist(), frames=frames,
                     motion=compact(state["probe_move"]), loads=compact(np.linalg.norm(state["contact_force"][nodes], axis=1)))
    return dict(x=compact(m.x[nodes]), u=compact(state["u"][nodes]), fibers=fibers, probe=probe,
                markers=points, marker_count=len(markers),
                triangles=inv.reshape(-1, 3).tolist(), dim=m.d,
                support=case.controlled[nodes, :m.d].all(axis=1).astype(int).tolist())


def ib_preview_indices(details, limit=12000):
    """Stratify by measurement, case and role. A global stride aliases interleaved components."""
    if len(details) <= limit:
        return range(len(details))
    groups = {}
    for i, row in enumerate(details):
        groups.setdefault(tuple(row[k] for k in _IB_GROUP_FIELDS), []).append(i)

    def discrepancy(i):
        return abs(details[i]["standardized_error"])

    peaks = [max(ids, key=discrepancy) for ids in groups.values()]
    if len(groups) >= limit:
        return sorted(sorted(peaks, key=discrepancy, reverse=True)[:limit])
    selected = list(peaks)
    # Allocate remaining slots in proportion to group size, then sample within each group.
    available, population = limit-len(groups), len(details)-len(groups)
    seen = assigned = 0
    for ids, peak in zip(groups.values(), peaks):
        ids.remove(peak)
        seen += len(ids)
        target = seen*available//population
        count = target-assigned
        selected.extend(ids[(2*j+1)*len(ids)//(2*count)] for j in range(count))
        assigned = target
    return sorted(selected)


def ib_write_report(search, data, description, details, previews, template, *, pending=False):
    """Embed data as non-executable JSON, including only a bounded preview of large tracking clouds."""
    fields = ("case", "channel", "kind", "component", "unit", "role", "observed", "predicted",
              "standardized_error", "sample", "region", "scope", "frame", "shear")
    summary = [[details[i][k] for k in fields] for i in ib_preview_indices(details)]
    preview = dict(data, groups=data["groups"][:1000])
    angles = data.get("angle_check")
    if angles and "groups" in angles:
        preview["angle_check"] = dict(angles, groups=angles["groups"][:1000], group_count=len(angles["groups"]))
    fine = data.get("refinement")
    if fine and "groups" in fine:
        preview["refinement"] = dict(fine, groups=fine["groups"][:1000], group_count=len(fine["groups"]))
    info = dict(result=preview, description=description, samples=summary, meshes=previews,
                history=search.iterates, group_count=len(data["groups"]))
    payload = ib_json(info).replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    ib_require(template.count("{{INVERSE_DATA}}") == 1, "Invalid report template.")
    name = "report.pending" if pending else "report.html"
    ib_atomic(search.folder/name, template.replace("{{INVERSE_DATA}}", payload))


def ib_final(search, stop, diagnosis, profile, template, noise=None, *, pending=False):
    study, par, root = search.study, search.par, search.folder
    settings = study.settings
    values = search.best.values if search.best is not None else par.initial
    # The complete model is frozen and saved before the first held-out state is requested.
    ib_save(root/"frozen.json", dict(values=values, termination=stop, before_solve=search.calls+1))
    pred = np.full(len(study.rows), np.nan)
    initial = np.full_like(pred, np.nan)
    models = study.materials.fiber_fields(values)
    regional = dict(region=study.materials.tags, **{f"fiber{i+1}": f for i, f in enumerate(models)})
    for i, (name, law, pair, raw) in enumerate(study.materials.layers, 1):
        mask = study.materials.tags == i
        for key in _IB_LAWS[law][1]:
            regional.setdefault("material_"+key, np.zeros(len(mask)))[mask] = values[name+"."+key]
    np.savez_compressed(root/"material.npz", **regional)
    cases, previews, increments = [], [], []
    search.stage = "Checking frozen model"
    fit_solves = search.calls
    for i, case in enumerate(study.cases, 1):
        folder = root/"best"/f"case_{i:03}"
        state = search._run(case, values, folder, True)
        increments.extend(state.get("increments", []))
        study.predictions(case, state, pred, False)
        measurement_ids = [i for i, row in enumerate(study.rows) if row["case"] == case.name]
        pvd = folder/"output"/"solution.pvd"
        ib_atomic(pvd, '<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n'
                       '<Collection><DataSet timestep="0" group="" part="0" file="solution.vtu"/></Collection>\n'
                       '</VTKFile>\n')
        probe_state = ({k: state[k] for k in ("probe_move", "probe_force", "contact_force", "tool_force")}
                       if case.probe else {})
        np.savez_compressed(folder/"state.npz", **probe_state, u=state["u"], F=state["F"], J=state["jacobian"],
                            reaction=state["reaction"], sides=case.sides, samples=np.array(measurement_ids, dtype=int),
                            predicted=pred[measurement_ids])
        if settings["mode"] == "fit" and measurement_ids:
            try:
                base_folder = search.work/f"baseline_{i:03}"
                baseline = search._run(case, par.initial, base_folder, True)
                study.predictions(case, baseline, initial, False)
                shutil.rmtree(base_folder)
            except (IBSolveError, np.linalg.LinAlgError) as exc:
                search.notices.append(f"No start comparison for {case.name}. {str(exc)[:150]}")
        cases.append(dict(name=case.name, role=case.role, folder=str(folder.relative_to(root).as_posix()),
                          kind=case.kind, value=state["amplitude"], region=case.region,
                          unit=study.units.labels[_IB_OBS_KIND[case.kind]], force_balance=state["balance"],
                          min_J=float(state["jacobian"].min()), max_J=float(state["jacobian"].max()),
                          max_displacement=float(np.linalg.norm(state["u"], axis=1).max()),
                          state_digest=ib_file_sha(folder/"state.npz"),
                          pvd_digest=ib_file_sha(pvd),
                          vtu_digest=ib_file_sha(folder/"output"/"solution.vtu")))
        if case.probe:
            p = case.probe
            cases[-1]["probe"] = dict(formulation=p.formulation, radius=p.radius, clearance=p.gap, target=p.target.tolist(),
                axis=p.axis.tolist(), dhat=p.dhat, stiffness=p.stiffness, barrier_mpa=p.scale,
                segments=p.segments, faceting_error=p.error, path=state["increments"], **state["contact"])
            if min(step["sphere_gap"] for step in state["increments"]) < -p.eps:
                search.notices.append(f"{case.name} clears the faceted tool but overlaps the nominal smooth sphere. "
                                      "Increase probe resolution and compare the response.")
        if i <= 12:
            previews.append(ib_report_model(study, state, case, models, measurement_ids, pred))
    if increments:
        ib_csv(root/"increments.csv", increments, list(dict.fromkeys(k for row in increments for k in row)))
    probes = [dict(case=c["name"], role=c["role"], length_unit=study.units.labels["length"],
                   force_unit=study.units.labels["force"],
                   **{k: v for k, v in c["probe"].items() if k not in ("axis", "target", "path")})
              for c in cases if "probe" in c]
    if probes:
        ib_csv(root/"indentation.csv", probes)
    if not np.isfinite(pred).all():
        raise IBSolveError("Missing predictions during independent replay.")
    if search.best is not None and not np.allclose((pred[study.fit]-study.y[study.fit])/study.sd[study.fit],
                                                   search.best.z, rtol=1.e-5, atol=1.e-5):
        raise IBSolveError("Frozen model failed replay. Check the solver build and thread repeatability.")
    comparison = ib_angle_comparison(search, values, pred) if settings.get("angle_check") else None
    probe_checks = ib_probe_comparison(search, values, pred, cases) if study.probe_checks else []
    refinement = ib_refinement(search, values, pred)
    details, groups = ib_summary_rows(study, pred, initial)
    if details:
        ib_csv(root/"measurements.csv", details)
        ib_csv(root/"groups.csv", groups)
    def rms(mask):
        if not mask.any():
            return None
        return float(np.sqrt(np.mean(((pred[mask]-study.y[mask])/study.sd[mask])**2)))
    parameters = []
    for i, name in enumerate(par.names):
        scope, key = name.rsplit(".", 1)
        if key == "load":
            unit = study.units.labels[_IB_OBS_KIND[study.by_name[scope].kind]]
        elif key in ("angle", "elevation", "kappa", "nu", "alpha", "k2", "D"):
            unit = {"angle": "deg", "elevation": "deg", "D": "1/"+study.units.labels["stress"]}.get(key, "1")
        else:
            unit = study.units.labels["stress"]
        parameters.append(dict(name=name, targets=", ".join(par.paths[i]), unit=unit,
                               initial=par.initial[name], value=values[name],
                               lower=float(par.bounds[i, 0]), upper=float(par.bounds[i, 1]),
                               local_sd=diagnosis["local_sd"][i] if "local_sd" in diagnosis else None))
    if parameters:
        ib_csv(root/"parameters.csv", parameters)
    if search.iterates:
        ib_csv(root/"history.csv", search.iterates)
    if profile:
        ib_csv(root/"profile.csv", profile, keys=("parameter", "value", "objective", "data_cost", "stop"))
    if "by_experiment" in diagnosis:
        contributions = [dict(case=row["case"], channel=row["channel"],
                              **dict(zip(par.names, row["sensitivities"]))) for row in diagnosis["by_experiment"]]
        ib_csv(root/"sensitivity.csv", contributions)
    if study.fit.any() and rms(study.fit) > 2:
        search.notices.append("Training RMS exceeds two measurement standard deviations. "
                              "Inspect residuals, units, supports, mesh and constitutive assumptions.")
    if (~study.fit).any() and rms(~study.fit) > 2:
        search.notices.append("Held-out RMS exceeds two measurement standard deviations. "
                              "Inspect each channel before using these estimates to predict new loads.")
    data = dict(schema=1, mode=settings["mode"], stop=stop, calls=search.calls, search_calls=fit_solves,
                training_count=int(study.fit.sum()), check_count=int((~study.fit).sum()),
                elapsed=time.monotonic()-search.run_start, failures=search.failures, starts=search.starts,
                objective=search.best.cost if search.best is not None else None,
                fit_rms=rms(study.fit), check_rms=rms(~study.fit), parameters=parameters, values=values,
                warnings=list(dict.fromkeys(study.warnings+search.notices)), diagnosis=diagnosis, profile=profile,
                noise=noise, correlated_groups=len(study.noise.blocks),
                law=study.materials.layers[0][1], paired=study.materials.layers[0][2],
                cases=cases, groups=groups, refinement=refinement, angle_check=comparison,
                probe_checks=probe_checks, synthetic_source=study.spec.get("synthetic_source"),
                material_digest=ib_file_sha(root/"material.npz"),
                study_digest=ib_digest(study.spec, study.mesh.arrays), manifest_digest=search.manifest_digest,
                exports={p.name:ib_file_sha(p) for p in sorted(root.glob("*.csv"))},
                measured_digest=ib_file_sha(root/"measurements.csv") if details else None,
                model_units=study.units.labels, settings=settings, nodes=study.mesh.n, elements=len(study.mesh.c))
    ib_save(root/("results.pending" if pending else "results.json"), data)
    ib_write_report(search, data, study.summary(), details, previews, template, pending=pending)
    return data


def ib_check_subdivision(coarse, fine):
    """The same total area alone cannot establish that the same tissue or support was sampled."""
    for (label, boundary), ids in coarse.selected.items():
        mask = np.zeros(len(coarse.facets) if boundary else len(coarse.c), dtype=bool)
        mask[ids] = True
        expected = mask[fine.parent_facets] if boundary else np.repeat(mask, 2**coarse.d)
        ib_require(np.array_equal(np.flatnonzero(expected), fine.select(label, boundary)),
                   f"Subdivision changed the region {label}. Use facet tags, body IDs or a mesh-aligned box.")


def ib_refinement(search, physical, pred):
    study, mesh = search.study, search.study.mesh
    mode = study.settings.get("refine", "off")
    if mode == "off":
        return {}
    search.stage = "Checking mesh sensitivity"
    root = search.folder/"refinement"
    root.mkdir()
    try:
        if mode == "tube":
            ib_require("tube" in study.spec, "Rebuilding the tube requires the procedural wall mesh.")
            ib_require(not any(label.startswith("box:") for label, _ in mesh.selected),
                       "A rebuilt wall can change box selections. Choose wall tags or material layers.")
            options = dict(study.spec["tube"])
            for k in ("layers", "sectors", "rings"):
                options[k] *= 2
            arrays = ib_tube(**options)
            arrays["bodies"] = (arrays["bodies"]+1)//2
        else:
            arrays = ib_refine(mesh)
        refined = IBStudy(study.spec, arrays)
        if mode == "split":
            ib_check_subdivision(mesh, refined.mesh)
            ib_require(np.all(refined.materials.tags == np.repeat(study.materials.tags, 2**mesh.d)),
                       "Refinement changed the tissue assigned by a box. Use body tags or primitive groups.")
            for a, b in zip(study.cases, refined.cases):
                for bc, new in zip(a.parts, b.parts):
                    ib_require(np.isclose(bc["area"], new["area"], rtol=1.e-7, atol=0),
                               "Refinement changed a boundary selection. Use explicit facet tags.")
        fine = np.full_like(pred, np.nan)
        for i, case in enumerate(refined.cases):
            search.guard()
            path = root/f"case_{i+1:03}"
            search.calls += 1
            search.progress(f"Mesh check   ·   {case.name}")
            state = ib_solve(refined, case, physical, path, search.binary, search.cancel)
            refined.predictions(case, state, fine, False)
        if not np.isfinite(fine).all():
            raise IBSolveError("Missing refined predictions.")
        delta = (fine-pred)/study.sd
        groups = {}
        rows = []
        for i, r in enumerate(study.rows):
            keys = _IB_GROUP_FIELDS
            key = tuple(r[k] for k in keys)
            groups.setdefault(key, []).append(i)
            rows.append(dict(zip(keys, key), sample=r["sample"], observed=r["observed"],
                             original=pred[i], refined=fine[i], delta=fine[i]-pred[i], sigma=r["sigma"],
                             difference_in_sigma=delta[i]))
        result = []
        for key, ids in groups.items():
            denom = np.linalg.norm(pred[ids])
            difference = np.linalg.norm(fine[ids]-pred[ids])
            result.append(dict(zip(keys, key), n=len(ids), rms=float(difference/math.sqrt(len(ids))),
                               relative_l2=float(difference/denom) if denom > 1e-15 else None,
                               normalized_rms=float(np.linalg.norm(delta[ids])/math.sqrt(len(ids)))))
        peak = max((g["normalized_rms"] for g in result), default=0.)
        if peak > 1.:
            search.notices.append(f"Mesh changes exceed the measurement uncertainty in at least one group "
                                  f"(up to {peak:.2f} σ RMS). Check resolution before interpreting the fit.")
        if rows:
            ib_csv(search.folder/"mesh_check.csv", rows)
        return dict(mode=mode, elements=len(refined.mesh.c), nodes=refined.mesh.n, groups=result, peak=peak)
    except (IBInputError, IBSolveError, np.linalg.LinAlgError, FloatingPointError) as exc:
        search.notices.append("Mesh check incomplete. "+str(exc))
        return dict(mode=mode, failure=str(exc))


def ib_angle_comparison(search, values, predicted):
    """Challenge a frozen paired-fiber fit with one alternative, without searching held-out data."""
    study = search.study
    key = study.materials.layers[0][0]+".angle"
    angle = values[key]
    other = 90.-angle
    result = dict(parameter=key, angle=angle, alternative=other)
    if abs(angle-other) < 1.e-5:
        return dict(result, skipped="The two angles coincide at 45°.")
    if key in study.parameters.active:
        lo, hi = study.parameters.bounds[study.parameters.names.index(key)]
        if not lo <= other <= hi:
            return dict(result, skipped="The complementary angle is outside the chosen bounds.")
    elif not 0. <= other <= 90.:
        return dict(result, skipped="Use a paired angle between 0° and 90° for this comparison.")
    alternate = dict(values)
    alternate[key] = other
    alt = np.full_like(predicted, np.nan)
    search.stage = "Testing complementary angle"
    try:
        for j, case in enumerate(study.cases, 1):
            folder = search.folder/"complement"/f"case_{j:03}"
            state = search._run(case, alternate, folder, True)
            study.predictions(case, state, alt, False)
    except (IBSolveError, np.linalg.LinAlgError, FloatingPointError) as exc:
        search.notices.append("Complementary angle check incomplete. "+str(exc))
        return dict(result, failure=str(exc))
    grouped, records = {}, []
    for i, row in enumerate(study.rows):
        group = tuple(row[k] for k in _IB_GROUP_FIELDS)
        grouped.setdefault(group, []).append(i)
        records.append(dict(zip(_IB_GROUP_FIELDS, group), sample=row["sample"], observed=study.y[i],
                            predicted=predicted[i], alternative=alt[i], sigma=study.sd[i],
                            difference_in_sigma=(alt[i]-predicted[i])/study.sd[i]))
    ib_csv(search.folder/"angle_check.csv", records)
    summary = []
    for group, ids in grouped.items():
        z = (alt[ids]-predicted[ids])/study.sd[ids]
        summary.append(dict(zip(_IB_GROUP_FIELDS, group), n=len(ids),
                            predicted=float(np.mean(predicted[ids])), alternative=float(np.mean(alt[ids])),
                            normalized_rms=float(np.sqrt(np.mean(z*z)))))
    fit = [v["normalized_rms"] for v in summary if v["role"] == "fit"]
    if fit and max(fit) < 1.:
        search.notices.append("The two paired angles change each training group's RMS prediction by less than "
                              "one measurement standard deviation. Treat the angle as potentially ambiguous.")
    return dict(result, groups=summary)


def ib_probe_comparison(search, values, predicted, cases):
    """One numerical perturbation at a time. Reproduce the same depth, tissue and observations."""
    import copy
    study = search.study
    checks, samples = [], []
    for i, (case, record) in enumerate(zip(study.cases, cases), 1):
        p = case.probe
        if not p:
            continue
        reference = record["probe"]["compression"]
        ids = [j for j, row in enumerate(study.rows) if row["case"] == case.name]
        changes = dict(resolution=dict(segments=p.segments*2), distance=dict(dhat=p.dhat*.5),
                       stiffness=dict(barrier_mpa=p.scale*2.), increments={})
        for key in study.probe_checks:
            search.guard()
            trial = copy.copy(study)
            trial.settings = dict(study.settings)
            if key == "increments":
                trial.settings["load_steps"] *= 2
            entry = dict(case=case.name, role=case.role, check=key, reference_force=reference,
                         force_unit=study.units.labels["force"], length_unit=study.units.labels["length"],
                         segments=p.segments, dhat=p.dhat, barrier_mpa=p.scale, load_steps=trial.settings["load_steps"])
            entry.update(changes[key])
            checks.append(entry)
            path = search.folder/"probe_checks"/key/f"case_{i:03}"
            try:
                candidate = IBCase(dict(study.spec["cases"][i-1], **changes[key]), study.mesh, study.units)
                search.calls += 1
                search.stage = "Probe sensitivity"
                search.progress(f"Checking {key}   ·   {case.name}")
                state = ib_solve(trial, candidate, values, path, search.binary, search.cancel)
                # The comparison shares all sensor frames, positions and sample indices.
                alt = np.full_like(predicted, np.nan)
                study.predictions(case, state, alt, False)
                delta = (alt[ids]-predicted[ids])/study.sd[ids]
                force = state["contact"]["compression"]
                entry.update(force=force, delta_force=force-reference, gap=state["contact"]["gap"],
                             sphere_gap=state["contact"]["sphere_gap"], min_J=float(state["jacobian"].min()),
                             peak_sigma=float(np.max(abs(delta))) if ids else None)
                for j, z in zip(ids, delta):
                    row = study.rows[j]
                    samples.append(dict(check=key, **{k:row[k] for k in _IB_GROUP_FIELDS},
                                        sample=row["sample"], original=predicted[j], variant=alt[j],
                                        sigma=row["sigma"], difference_in_sigma=z))
            except (IBInputError, IBSolveError, np.linalg.LinAlgError, FloatingPointError) as exc:
                entry["failure"] = str(exc)
                search.notices.append(f"{case.name} probe {key} check incomplete. {exc}")
    if checks:
        ib_csv(search.folder/"probe_checks.csv", checks, list(dict.fromkeys(k for row in checks for k in row)))
    if samples:
        ib_csv(search.folder/"probe_measurements.csv", samples)
    peak = max((v.get("peak_sigma") or 0. for v in checks), default=0.)
    if peak > 1.:
        search.notices.append(f"Probe settings change at least one response by more than its uncertainty "
                              f"(up to {peak:.2f} σ). Review probe sensitivity.")
    return checks
