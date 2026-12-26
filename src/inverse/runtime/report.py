"""Portable analysis with consistent units. No observer values enter the held-out simulations."""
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
        key = tuple(r[x] for x in ("role", "case", "channel", "kind", "component", "region", "unit"))
        groups.setdefault(key, []).append(i)
    summary = []
    for key, indices in groups.items():
        role, case, label, kind, comp, region, unit = key
        x, y = predicted[indices], study.y[indices]
        d = x-y
        base = initial[indices]-y
        rms = lambda v: float(np.linalg.norm(v)/math.sqrt(len(v)))
        summary.append(dict(case=case, role=role, channel=label, kind=kind, component=comp, region=region,
                            unit=unit, n=len(x), rms=rms(d), bias=float(d.mean()), max_abs=float(abs(d).max()),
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
    return dict(x=compact(m.x[nodes]), u=compact(state["u"][nodes]), fibers=fibers,
                markers=points, marker_count=len(markers),
                triangles=inv.reshape(-1, 3).tolist(), dim=m.d,
                support=case.controlled[nodes, :m.d].all(axis=1).astype(int).tolist())


def ib_write_report(search, data, description, details, previews, template):
    """Embed data as non-executable JSON, including only a bounded preview of large tracking clouds."""
    summary = []
    seen = set()
    for i, row in enumerate(details):
        key = tuple(row[k] for k in ("channel","kind","component","role","unit"))
        if len(summary) < 12000 and (key not in seen or i % max(1, math.ceil(len(details)/8000)) == 0):
            seen.add(key)
            summary.append([row[k] for k in ("case", "channel", "kind", "component", "unit",
                                              "role", "observed", "predicted", "standardized_error", "sample")])
    info = dict(result=data, description=description, samples=summary, meshes=previews,
                history=search.iterates, groups=data["groups"][:1000])
    payload = ib_json(info).replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    ib_require(template.count("{{INVERSE_DATA}}") == 1, "Invalid report template.")
    ib_atomic(search.folder/"report.html", template.replace("{{INVERSE_DATA}}", payload))


def ib_final(search, stop, diagnosis, profile, template, noise=None):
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
    cases, previews = [], []
    search.stage = "Checking frozen model"
    fit_solves = search.calls
    for i, case in enumerate(study.cases, 1):
        folder = root/"best"/f"case_{i:03}"
        state = search._run(case, values, folder, True)
        study.predictions(case, state, pred, False)
        measurement_ids = [i for i, row in enumerate(study.rows) if row["case"] == case.name]
        pvd = folder/"output"/"solution.pvd"
        ib_atomic(pvd, '<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n'
                       '<Collection><DataSet timestep="0" group="" part="0" file="solution.vtu"/></Collection>\n'
                       '</VTKFile>\n')
        np.savez_compressed(folder/"state.npz", u=state["u"], F=state["F"], J=state["jacobian"],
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
        if i <= 12:
            previews.append(ib_report_model(study, state, case, models, measurement_ids, pred))
    if not np.isfinite(pred).all():
        raise IBSolveError("Missing predictions during independent replay.")
    if search.best is not None and not np.allclose((pred[study.fit]-study.y[study.fit])/study.sd[study.fit],
                                                   search.best.z, rtol=1.e-5, atol=1.e-5):
        raise IBSolveError("Frozen model failed replay. Check the solver build and thread repeatability.")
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
                cases=cases, groups=groups, refinement=refinement, material_digest=ib_file_sha(root/"material.npz"),
                study_digest=ib_digest(study.spec, study.mesh.arrays),
                measured_digest=ib_file_sha(root/"measurements.csv") if details else None,
                model_units=study.units.labels, settings=settings, nodes=study.mesh.n, elements=len(study.mesh.c))
    ib_save(root/"results.json", data)
    ib_write_report(search, data, study.summary(), details, previews, template)
    return data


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
            options = dict(study.spec["tube"])
            for k in ("layers", "sectors", "rings"):
                options[k] *= 2
            arrays = ib_tube(**options)
            arrays["bodies"] = (arrays["bodies"]+1)//2
        else:
            arrays = ib_refine(mesh)
        refined = IBStudy(study.spec, arrays)
        if mode == "split":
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
            keys = ("case", "channel", "kind", "component", "region", "unit")
            key = tuple(r[k] for k in keys)
            groups.setdefault(key, []).append(i)
            rows.append(dict(zip(keys, key), sample=r["sample"], role=r["role"], observed=r["observed"],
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
