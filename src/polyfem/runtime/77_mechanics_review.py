# Extra numerical checks run on the explicit Check Setup action. They do
# not silently modify a load, introduce a constraint, or launch anything.

def _support_rank(points, fixed):
    """Rank of prescribed components on translation + omega x (x - centre)."""
    xyz = np.asarray(points, dtype=np.float64)
    if not len(xyz):
        return 0
    xyz = xyz - xyz.mean(axis=0)
    scale = np.ptp(xyz, axis=0).max()
    if scale > 0:
        xyz /= scale
    # Reduce blocks of tall, slender constraint matrices by QR. The final
    # SVD sees the same singular values without squaring the condition number.
    upper = np.empty((0, 6))
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        indices = np.flatnonzero(fixed[:, a])
        for start in range(0, len(indices), 8192):
            p = xyz[indices[start:start + 8192]]
            rows = np.zeros((len(p), 6))
            rows[:, a] = 1
            rows[:, 3 + b] = p[:, c]
            rows[:, 3 + c] = -p[:, b]
            upper = np.linalg.qr(np.vstack((upper, rows)), mode="r")
    if not len(upper):
        return 0
    s = np.linalg.svd(upper, compute_uv=False)
    return int(np.count_nonzero(s > 1e-10 * s[0]))


def _support_review(parent, geo, plan, warnings, notes):
    # Connect through the volume, not the boundary. A hollow body with two
    # separate surface shells can still be one mechanically connected piece.
    volume = parent.node(f"geo_{geo}").geometry()
    connected = hou.Geometry()
    verb = hou.sopNodeTypeCategory().nodeVerb("connectivity")
    verb.setParms({"connecttype": 0, "attribname": "pf_support_component"})
    verb.execute(connected, [volume])
    labels = np.frombuffer(connected.pointIntAttribValuesAsString(
        "pf_support_component"), dtype=np.int32)
    tags = np.frombuffer(connected.pointIntAttribValuesAsString("msh_pt_id"),
                         dtype=np.int32)
    # Convert surface IDs to offsets in the source coordinates.
    vids = plan["point_vids"]
    offsets = vids if tags.max() != len(tags) else np.argsort(tags)[vids]
    if not len(vids):
        return
    pieces = labels[offsets]
    surf = parent.node(f"null_{geo}").geometry()
    points = np.frombuffer(surf.pointFloatAttribValuesAsString("P"),
                           dtype=np.float32).reshape(-1, 3)
    if len(points) != len(vids) or not np.isfinite(points).all():
        raise ValueError("nonfinite or stale surface points")
    fixed = np.zeros((len(tags), 3), dtype=bool)
    for sid, entries in plan["conditions"].items():
        for key, entry in entries:
            if key != "dirichlet_boundary":
                continue
            dims = np.asarray(entry.get("dimension", [True] * 3), dtype=bool)
            corners = plan["face_vids"][plan["face_ids"] == sid]
            fixed[corners[corners >= 0]] |= dims
            fixed[vids[plan["point_ids"] == sid]] |= dims
    fixed = fixed[vids]
    order = np.argsort(pieces, kind="stable")
    cuts = np.flatnonzero(np.diff(pieces[order])) + 1
    groups = np.split(order, cuts)
    failed = []
    for index, group in enumerate(groups):
        if len(failed) >= 8:
            break
        held = group[fixed[group].any(axis=1)]
        rank = _support_rank(points[held], fixed[held])
        if rank < 6:
            example = int(tags[offsets[group[0]]])
            failed.append(f"piece {index + 1} near node tag {example} "
                          f"leaves {6 - rank} of 6 rigid motions free")
    if failed:
        warnings.append(f"Geometry {geo} supports. " + ". ".join(failed)
                        + (". Showing the first eight" if len(failed) == 8 else "")
                        + ". Check the selected points and constrained axes. A single "
                        "pinned point still allows rotation. Verify support by contact "
                        "before adding any constraints.")
    else:
        notes.append(f"Geometry {geo} supports remove all six rigid motions "
                     f"on each of {len(groups)} connected piece(s). This checks "
                     "prescribed components on the declared surface only.")


def _pressure_edges(faces):
    """Count edges used once and edges used more than twice, including quads."""
    pairs = []
    for width in (3, 4):
        f = faces[(faces[:, 3] < 0) == (width == 3), :width]
        if len(f):
            pairs.append(np.stack((f, np.roll(f, -1, axis=1)), axis=2).reshape(-1, 2))
    if not pairs:
        return 0, 0
    edges = np.concatenate(pairs)
    edges.sort(axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int((counts == 1).sum()), int((counts > 2).sum())


def _pressure_comparisons(linear, method, search):
    """Return menu, current token, proposed token, label and location."""
    if method != "Newton":
        return
    if search and search != "ResidualBacktracking":
        yield ("method", search, "ResidualBacktracking", "Residual Backtracking", "Solver > Line Search")
    if linear == "auto" or linear.endswith(("LDLT", "LLT", "::ConjugateGradient", "::MINRES")):
        yield ("solver", linear, "Eigen::SparseLU", "Eigen::SparseLU", "Solver > Linear")


def _pressure_settings(linear, method, search):
    """Suggest one independent comparison at a time for an open follower load."""
    advice = [f"{label} under {where}" for _, _, _, label, where in
              _pressure_comparisons(linear, method, search)]
    if not advice:
        return ""
    return " If convergence stalls, compare " + " and ".join(advice) + (
        " separately." if len(advice) > 1 else ".")


def _pressure_review(parent, geo, plan, warnings):
    # A single uniform pressure can span named face sets. Count the physical
    # rim of faces carrying the same complete load, including the time law.
    # Cavity entries define separate volumes even when their values agree.
    groups = {}
    for sid, conditions in plan["conditions"].items():
        for key, entry in conditions:
            if key in ("pressure_boundary", "pressure_cavity"):
                name = sid if key == "pressure_cavity" else json.dumps(entry, sort_keys=True)
                groups.setdefault((key, name), []).append(sid)
    open_patches = []
    needs_mesh_review = False
    for (key, _), ids in groups.items():
        faces = plan["face_vids"][np.isin(plan["face_ids"], ids)]
        rim, shared = _pressure_edges(faces)
        if not (rim or shared):
            continue
        names = ", ".join(str(i) for i in ids[:4])
        if len(ids) > 4:
            names += f" and {len(ids) - 4} more"
        counts = [f"{n} {kind} edge{'s' if n != 1 else ''}"
                  for n, kind in ((rim, "open"), (shared, "nonmanifold")) if n]
        desc = f"{names} ({', '.join(counts)})"
        if shared or key == "pressure_cavity":
            needs_mesh_review = True
        if key == "pressure_cavity":
            warnings.append(f"Geometry {geo} • Cavity on boundary {desc}. "
                            "A cavity needs a closed surface. Check for missing faces.")
        else:
            open_patches.append(desc)
    if open_patches:
        first = " • ".join(open_patches[:4])
        if len(open_patches) > 4:
            first += f" • plus {len(open_patches) - 4} more pressure groups"
        advice = "" if needs_mesh_review else _pressure_settings(*(
            _menu_token(parent, p) for p in ("solver", "solver_nl", "method")))
        warnings.append(
            f"Geometry {geo} • Follower pressure on {first}. "
            "The load can oppose energy descent and make the system nonsymmetric."
            + advice + " Check force balance.")
    # False vetoes shortcuts if any load needs a topology review. None means
    # this geometry has no open follower loads.
    return False if needs_mesh_review else (True if open_patches else None)


def _surface_crossings(first, second):
    """A broad-phase box filter and Houdini's surface intersection test."""
    a, b = first.boundingBox(), second.boundingBox()
    if (not a.isValid() or not b.isValid()
            or any(hi < lo for hi, lo in zip(a.maxvec(), b.minvec()))
            or any(hi < lo for hi, lo in zip(b.maxvec(), a.minvec()))):
        return 0
    verb = hou.sopNodeTypeCategory().nodeVerb("intersectionanalysis")
    verb.setParms({"useproxtol": 0})
    out = hou.Geometry()
    verb.execute(out, [first, second])
    return out.intrinsicValue("pointcount")


def _review_contacts(parent, geos, obstacles, warnings, notes):
    surfaces = []
    for geo in geos + obstacles:
        if transform_is_animated(parent, geo):
            notes.append(f"Geometry {geo} moves. Check its contact at the "
                         "start frame separately.")
            continue
        node = parent.node(("transform_" if geo in obstacles else "null_") + str(geo))
        if node is not None:
            surfaces.append((geo, node.geometry()))
    inspected = 0
    for j, (second, b) in enumerate(surfaces):
        for first, a in surfaces[:j]:
            if first in obstacles and second in obstacles:
                continue
            if inspected >= 64:
                notes.append("Initial contact inspection stopped at 64 geometry "
                             "pairs. Check additional pairs separately.")
                return
            inspected += 1
            if _surface_crossings(a, b):
                warnings.append(f"Geometries {first} and {second} have touching "
                                "or intersecting surfaces at rest. Inspect the "
                                "starting gap and transforms before running contact.")
    if inspected:
        notes.append(f"Checked {inspected} static surface pair(s) for crossings. "
                     "Containment, self-contact, tiny gaps and motion need separate checks.")


def _review_mechanics(parent, plans, simulated, obstacles, warnings, notes):
    def inspect(label, fn, *args):
        try:
            return fn(*args)
        except (hou.Error, ValueError, IndexError, np.linalg.LinAlgError) as exc:
            warnings.append(f"{label} could not be checked. {_error_text(exc)}")
            return False
    pressure = []
    for geo, plan in plans.items():
        if parent.evalParm("quasistatic"):
            inspect(f"Geometry {geo} support", _support_review, parent,
                    geo, plan, warnings, notes)
        pressure.append(inspect(f"Geometry {geo} pressure", _pressure_review,
                                parent, geo, plan, warnings))
    if parent.evalParm("enable") and simulated:
        inspect("Static contact", _review_contacts, parent, simulated,
                obstacles, warnings, notes)
    if not simulated:
        return
    diagonal = _model_diagonal(parent, simulated)
    if diagonal:
        if parent.evalParm("units"):
            length, mass, time_unit = [parent.evalParm(k).strip()
                                       for k in ("length", "mass", "time")]
            if not all((length, mass, time_unit)):
                warnings.append("Complete the length, mass and time units.")
            else:
                notes.append(f"Model diagonal {diagonal:.5g} {length}. Check "
                             f"density in {mass}/({length})³ and stress in "
                             f"{mass}/(({length})·({time_unit})²).")
            if not parent.evalParm("char_length") > 0:
                warnings.append("Characteristic Length must be positive. Check the Units settings.")
        else:
            notes.append(f"Model diagonal {diagonal:.5g} in mesh coordinates. "
                         "Keep loads, dimensions and materials in one unit system.")
    for geo in simulated:
        for vol in range(1, parent.evalParm(f"num_volumes{geo}") + 1):
            model = material_token(parent, geo, vol)
            if model == "MaterialSum":
                model = parent.parm(f"matrix_model{geo}_{vol}").evalAsString()
            if model in _E_NU_MODELS:
                nu = parent.evalParm(f"nu{geo}_{vol}")
                if 0.49 <= nu < 0.5:
                    ratio = 2 * (1 + nu) / (3 * (1 - 2 * nu))
                    notes.append(f"Geometry {geo} subdomain {vol} is nearly "
                                 f"incompressible (bulk/shear ratio {ratio:.4g}). "
                                 "Check conditioning and convergence with mesh refinement.")
    if parent.evalParm("extra_params_json").strip():
        notes.append("Additional JSON can override the settings checked here. "
                     "Verify the exported input before solving.")
    return True in pressure and False not in pressure
