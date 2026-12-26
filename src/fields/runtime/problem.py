"""Validate physical controls and lower one problem to the fork's strict schema."""
import ast
import json
import re

_PROBLEMS = {
    "laplace": ("Laplacian", "Laplace / Poisson", "solution"),
    "diffusion": ("Laplacian", "Transient diffusion", "solution"),
    "electric": ("Electrostatics", "Electrostatics", "solution"),
    "helmholtz": ("Helmholtz", "Helmholtz", "solution"),
    "biharmonic": ("Bilaplacian", "Biharmonic", "solution"),
    "stokes": ("Stokes", "Stokes flow", "velocity"),
    "navier": ("NavierStokes", "Navier–Stokes flow", "velocity"),
    "thermo": ("ThermoElasticity", "Thermoelasticity", "temperature"),
    "fit_material": ("LinearElasticity", "Fit Young’s modulus", "solution"),
    "fit_shape": ("LinearElasticity", "Optimize rest shape", "solution"),
}
_UNARY = frozenset("sin cos tan asin acos atan sinh cosh tanh exp ln log log10 sqrt abs ceil floor".split())
_BINARY = frozenset(("atan2", "pow", "min", "max"))


def _expr(raw, label, dim, transient):
    """Accept a conservative TinyExpr subset, never evaluate input as Python."""
    text = str(raw).strip()
    if not text:
        raise hou.NodeError(f"{label} is empty. Enter a number or formula.")
    try:
        number = float(text)
    except ValueError:
        pass
    else:
        if not math.isfinite(number):
            raise hou.NodeError(f"{label} must be finite.")
        return number
    variables = {"x", "y", "pi", "e"}
    if dim == 3:
        variables.add("z")
    if transient:
        variables.add("t")

    def valid(expr):
        if isinstance(expr, ast.Constant):
            return type(expr.value) in (int, float) and math.isfinite(float(expr.value))
        if isinstance(expr, ast.Name):
            return expr.id in variables
        if isinstance(expr, ast.UnaryOp):
            return isinstance(expr.op, (ast.UAdd, ast.USub)) and valid(expr.operand)
        if isinstance(expr, ast.BinOp):
            return (isinstance(expr.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow))
                    and valid(expr.left) and valid(expr.right))
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and not expr.keywords:
            return ((len(expr.args) == 1 and expr.func.id in _UNARY
                     or len(expr.args) == 2 and expr.func.id in _BINARY)
                    and all(valid(arg) for arg in expr.args))
        return False

    try:
        if ("**" not in text and re.fullmatch(r"[a-zA-Z0-9.(),+*/^ \t-]+", text)
                and valid(ast.parse(text.replace("^", "**"), mode="eval").body)):
            return text
    except (SyntaxError, OverflowError, RecursionError):
        pass
    raise hou.NodeError(f"{label} — invalid formula {text!r}. Use {', '.join(sorted(variables))}, "
                        "standard math and ^ for powers. Give each component its own value.")


def _finite(node, name, positive=False):
    parm = node.parm(name)
    value = parm.eval()
    if not math.isfinite(value) or (positive and value <= 0):
        suffix = "finite and positive" if positive else "finite"
        raise hou.NodeError(f"{parm.description()} must be {suffix}.")
    return value


def _vector(raw, label, dim, transient):
    values = [_expr(v, f"{label} {axis}", dim, transient) for axis, v in zip("XYZ", raw)]
    if dim == 2 and values[2] != 0:
        raise hou.NodeError(f"{label} — use zero for Z on an XY mesh.")
    return values[:dim]


def _components(cells, point_count):
    """Disjoint sets of FE nodes with shared cell connectivity."""
    parent = np.arange(point_count, dtype=np.int64)
    while True:
        roots = parent[cells]
        lowest = roots.min(axis=1)
        if (lowest == roots.max(axis=1)).all():
            return parent
        # Use a snapshot of the roots, merging only toward smaller indices.
        for column in roots.T:
            np.minimum.at(parent, column, lowest)
        while not np.array_equal(parent, parent[parent]):
            parent = parent[parent]


def _check_anchors(mesh, ids, fixed, sim):
    labels = _components(mesh["cells"], len(mesh["points"]))
    roots = np.unique(labels)
    if len(roots) == 1:
        return
    for space in ((0, 1) if sim == "thermo" else (0,)):
        prescribed = [b["id"] for b in fixed if b.get("fe_space", 0) == space]
        points = mesh["facets"][np.isin(ids, prescribed), 0]
        missing = np.setdiff1d(roots, labels[points])
        if len(missing):
            kind = ("temperature" if space == 1 else "displacement" if sim in ("thermo", *_OPT)
                    else "velocity" if sim in _FLOW else "value")
            raise hou.NodeError(f"Each disconnected component needs a prescribed {kind}. "
                                f"Check the component containing point {missing[0]}.")


def _conditions(node, mesh, rows, ids, sim, transient):
    dim = mesh["dim"]
    fixed, flux, warnings = [], [], []
    def scalar(value, label):
        return _expr(value, label, dim, transient)

    for row in rows:
        side, label = row["id"], row["side_name"]
        if sim in _FLOW:
            action = row["flow_bc"]
            value = [0] * dim if action in ("wall", "outlet") else _vector(
                row["velocity"], label, dim, transient)
            (fixed if action in ("wall", "velocity") else flux).append(
                dict(id=side, value=value, fe_space=0))
        elif sim == "thermo":
            if row["temp_bc"] != "insulated":
                target = fixed if row["temp_bc"] == "value" else flux
                target.append(dict(id=side, value=scalar(row["temperature"], label), fe_space=1))
            if row["support"] != "free":
                value = [0] * dim if row["support"] == "fixed" else _vector(
                    row["motion"], label, dim, transient)
                fixed.append(dict(id=side, value=value, fe_space=0))
            if row["temp_bc"] == "insulated" and row["support"] == "free":
                warnings.append(f"{label} is free and insulated.")
        else:
            if sim == "biharmonic" and row["scalar_bc"] != "value":
                raise hou.NodeError("Biharmonic sidesets require prescribed values.")
            target = fixed if row["scalar_bc"] == "value" else flux
            target.append(dict(id=side, value=scalar(row["value"], label)))
    if not fixed:
        raise hou.NodeError("Prescribe at least one value, velocity or wall to anchor the problem.")
    if sim == "thermo":
        if not all(any(b["fe_space"] == s for b in fixed) for s in (0, 1)):
            raise hou.NodeError("Thermoelasticity needs a displacement support and a prescribed temperature.")
    _check_anchors(mesh, ids, fixed, sim)
    if sim == "biharmonic" and (ids == 0).any():
        raise hou.NodeError("Prescribe values on the full boundary for the biharmonic problem.")
    if sim in _FLOW and (ids == 0).any():
        warnings.append(f"{(ids == 0).sum()} unassigned facets have natural flow conditions, not walls.")
    # A shared edge can carry one fixed value per FE space. Expressions may
    # agree exactly there despite differing text (inflow profile and wall).
    owners = {}
    for entry in fixed:
        v = entry["value"]
        values = tuple(v) if isinstance(v, list) else (v,)
        if any(isinstance(x, str) for x in values):
            continue
        vertices = np.unique(mesh["facets"][ids == entry["id"]])
        space = entry.get("fe_space", 0)
        covered = owners.setdefault(space, np.zeros(len(mesh["points"]), dtype=np.int32))
        for other in np.unique(covered[vertices]):
            if not other:
                continue
            prior = next(b for b in fixed if b["id"] == other and b.get("fe_space", 0) == space)
            if v != prior["value"]:
                raise hou.NodeError(f"Sidesets #{other} and #{entry['id']} prescribe different "
                                    "constants at a shared vertex. Use compatible data.")
        covered[vertices] = entry["id"]
    bc = {"dirichlet_boundary": fixed}
    if flux:
        bc["neumann_boundary"] = flux
    if sim in _FLOW:
        bc["rhs"] = _vector(node.parmTuple("body").eval(), "Flow RHS", dim, transient)
    elif sim == "thermo":
        bc["rhs"] = [dict(fe_space=1, value=scalar(node.evalParm("heat_rhs"), "Thermal RHS"))]
    else:
        key = "biharmonic_rhs" if sim == "biharmonic" else "rhs"
        bc["rhs"] = scalar(node.evalParm(key), "RHS")
    return bc, warnings


def _orders(a, b):
    return [{"fe_space": 0, "order": a}, {"fe_space": 1, "order": b}]


def _physics(node, sim):
    kind, _, primary = _PROBLEMS[sim]
    material = {"type": kind}
    order = node.evalParm("order")
    fields = [primary]
    gradients = node.evalParm("gradients")
    if sim in _FLOW:
        material.update(viscosity=_finite(node, "viscosity", True), velocity_space_id=0,
                        pressure_space_id=1, rho=_finite(node, "density", True))
        order = _orders(2, 1)
        fields.append("pressure")
        if gradients:
            fields.extend(("solution_gradient", "pressure_gradient"))
    elif sim == "thermo":
        poisson = _finite(node, "poisson")
        if not -1 < poisson < 0.5:
            raise hou.NodeError("Poisson ratio must lie strictly between -1 and 0.5.")
        material.update(displacement_space_id=0, temperature_space_id=1,
                        T0=_finite(node, "reference"), alpha=_finite(node, "expansion"),
                        rho=_finite(node, "density", True),
                        heat_capacity=_finite(node, "capacity", True),
                        conductivity=_finite(node, "conductivity", True),
                        elastic_material={"type": "NeoHookean", "E": _finite(node, "young", True),
                                          "nu": poisson})
        order = _orders(1, 1)
        fields.extend(("displacement", "von_mises"))
        if gradients:
            fields.append("temperature_gradient")
    else:
        if sim == "diffusion":
            material["rho"] = 1.0 / _finite(node, "diffusivity", True)
        elif sim == "electric":
            material["epsilon"] = _finite(node, "epsilon", True)
        elif sim == "helmholtz":
            material["k"] = _finite(node, "wavenumber", True)
        elif sim == "biharmonic":
            material.update(solution_space_id=0, auxiliary_space_id=1)
            fields.append("auxiliary")
            order = _orders(1, 1)
        if isinstance(order, int) and order not in (1, 2):
            raise hou.NodeError("Choose solution order 1 or 2.")
        if gradients:
            fields.append("solution_gradient")
    return material, order, fields


def _time_settings(node, mesh, sim):
    count = node.evalParm("time_steps")
    tend = _finite(node, "tend", True)
    if count <= 0 or tend / count < 1.e-6:
        raise hou.NodeError("Use positive Time Steps and a step of at least 1e-6. "
                            "PolyFEM writes PVD times with six decimal places.")
    integrator = node.evalParm("integrator")
    initial = {"id": 1}
    if sim == "thermo":
        integrator = [{"type": "ImplicitNewmark", "fe_space": 0, "gamma": 0.6, "beta": 0.3025},
                      {"type": "ImplicitEuler", "fe_space": 1}]
        initial.update(fe_space=1, value=_expr(node.evalParm("initial_temperature"),
                                               "Initial temperature", mesh["dim"], False))
    elif sim in _FLOW:
        initial.update(fe_space=0, value=_vector(node.parmTuple("initial_velocity").eval(),
                                                 "Initial velocity", mesh["dim"], False))
    else:
        initial["value"] = _expr(node.evalParm("initial"), "Initial field", mesh["dim"], False)
    return (dict(tend=tend, time_steps=count, integrator=integrator),
            {"solution": [initial]})


def build_problem(node, mesh=None):
    """Return the entire validated export plan without touching the run directory."""
    sim = node.evalParm("simulation")
    if sim not in _PROBLEMS:
        raise hou.NodeError("Choose a supported simulation.")
    if mesh is None:
        mesh = domain(node)
    rows, ids, _ = boundary_plan(node, mesh)
    if sim in _OPT:
        return _optimization_plan(node, mesh, rows, ids, sim)
    transient = sim == "diffusion" or (sim in (*_FLOW, "thermo") and node.evalParm("transient"))
    bc, warnings = _conditions(node, mesh, rows, ids, sim, transient)
    material, order, fields = _physics(node, sim)
    if node.evalParm("max_threads") < 0:
        raise hou.NodeError("Maximum Threads must be zero (automatic) or positive.")
    if mesh["flipped"] and node.evalParm("mesh_source") in ("msh", "sop"):
        warnings.append(f"Reordered {mesh['flipped']:,} cells for positive orientation in the input copy.")
    if mesh["uncertain"]:
        warnings.append(f"Could not certify {mesh['uncertain']:,} hexahedra. Inspect mesh quality before running.")
    if sim == "helmholtz":
        warnings.append("Near resonance the system may be singular. Check the wavelength against mesh size.")
    output = {
        "directory": "../output/", "json": "../output/output.json",
        "advanced": {"save_time_sequence": bool(transient)},
        "paraview": {"file_name": "../output/fields.pvd", "volume": True, "surface": False,
                     "high_order_mesh": True, "async": False, "fields": fields,
                     "options": {"use_hdf5": False, "nodes": False}},
        "log": {"level": node.evalParm("log_level")},
    }
    if node.evalParm("write_log"):
        output["log"]["path"] = "../output/log.txt"
    advanced = {"bc_method": "sample"}
    if mesh["kind"] in ("tri", "tet"):
        # The generic simplex stiffness rule integrates gradients. Undifferentiated
        # products in the mixed auxiliary block and the wave term need degree 2p.
        # A quadratic velocity test times (v · grad)v needs degree 2 + 2 + 1.
        # Keep the fork's separate tensor-product and transient mass rules.
        if sim == "biharmonic":
            advanced["quadrature_order"] = 2
        elif sim == "helmholtz":
            advanced["quadrature_order"] = 2 * order
        elif sim == "navier":
            advanced["quadrature_order"] = 5
    data = {"geometry": [{"mesh": "domain.msh", "volume_selection": 1,
                          "surface_selection": [{"file": "sidesets.txt"}]}],
            "materials": material, "boundary_conditions": bc,
            "space": {"discr_order": order, "advanced": advanced},
            "solver": {"linear": {"solver": "Eigen::SparseLU"}}, "output": output}
    if transient:
        data["time"], data["initial_conditions"] = _time_settings(node, mesh, sim)
    json.dumps(data, allow_nan=False)
    return dict(data=data, mesh=mesh, rows=rows, ids=ids, warnings=warnings, simulation=sim)
