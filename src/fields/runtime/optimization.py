"""Native OptState inputs for a static, single-material displacement target."""


def _shape_interior_weights(vertices, moving, axis):
    """Allocate clearance to children most sensitive to axial boundary motion."""
    dim = vertices.shape[1]-1
    # For a simplex the directional derivatives of its barycentric
    # coordinates are constant. Larger |dN_i/dx| means that the child
    # opposite vertex i needs more room for a fixed interior point.
    edges = vertices[:, 1:, :dim] - vertices[:, :1, :dim]
    try:
        partial = np.linalg.inv(edges)[:, axis, :]
    except np.linalg.LinAlgError as exc:
        raise hou.NodeError("A measured cell is singular. Repair it before optimizing.") from exc
    derivative = np.column_stack((-partial.sum(axis=1), partial))
    magnitude = np.abs(derivative) * moving
    total = magnitude.sum(axis=1, keepdims=True)
    count = moving.sum(axis=1, keepdims=True)
    fraction = np.divide(magnitude, total, out=moving/count, where=total > 0)
    # Blend with uniform weights to keep every child strictly interior.
    # Reserve additional space for motion toward the opposite vertex.
    return np.where(moving, .5 * (1. + count*fraction), dim + 1.)


def _fit_mesh(mesh, measured, move):
    """Give a target facet its own simplex, preserving the original boundary.

    The fork's surface adjoint visits the local nodes of *every* exterior
    facet of a contributing element (AdjointTools::dJ_du_step). A node shared by
    two exterior facets can therefore be accumulated twice. Only subdivide
    those target cells. With constant coefficients, P1 and no body forces,
    the original affine solution is also in equilibrium at the new interior
    node. Leave extra clearance on the side that can move.
    """
    points, cells = mesh["points"], mesh["cells"]
    kind, dim = mesh["kind"], mesh["dim"]
    local = cells[:, np.asarray(_FACETS[kind])].reshape(-1, dim)
    keys = _row_keys(local)
    exterior = np.isin(keys, _row_keys(mesh["facets"])).reshape(len(cells), -1)
    measured_keys = _row_keys(measured)
    targets = np.isin(keys, measured_keys).reshape(len(cells), -1)
    split = targets.any(axis=1) & (exterior.sum(axis=1) > 1)
    parents = cells[split]
    if not len(parents):
        return mesh, 0
    vertices = points[parents]
    if move is None:
        interior = vertices.mean(axis=1)
    else:
        moving = np.isin(parents, np.unique(measured))
        weights = _shape_interior_weights(vertices, moving, move)
        interior = (vertices * weights[:, :, None]).sum(axis=1) / weights.sum(axis=1)[:, None]
    children = [cells[~split]]
    for corner in range(dim + 1):
        block = parents.copy()
        block[:, corner] = np.arange(len(points), len(points) + len(parents))
        children.append(block)
    refined = dict(mesh, points=np.vstack((points, interior)), cells=np.vstack(children))
    if _orient(refined["points"], kind, refined["cells"])[0]:
        raise hou.NodeError("Could not subdivide a measured cell safely. Check the mesh quality.")
    return refined, len(parents)


def _surface_measure(points, facets):
    xyz = points[facets]
    a = xyz[:, 1] - xyz[:, 0]
    areas = (np.linalg.norm(a, axis=1) if facets.shape[1] == 2
             else 0.5 * np.linalg.norm(np.cross(a, xyz[:, 2] - xyz[:, 0]), axis=1))
    if not len(areas) or not np.isfinite(areas).all() or np.any(areas <= 0):
        raise hou.NodeError("The measured sideset must have finite, positive length or area.")
    return areas


def _fit_boundary(mesh, rows, ids, sim, use_points):
    dim = mesh["dim"]
    fixed, traction, targets = [], [], []
    for row in rows:
        tag, kind = row["id"], row["fit_bc"]
        if row["measure"] and not use_points:
            if kind == "fixed":
                raise hou.NodeError(f"Sideset #{tag} cannot be both fixed and measured.")
            targets.append(tag)
        if kind == "fixed":
            fixed.append(dict(id=tag, value=[0.] * dim))
        elif kind == "traction":
            load = row["traction"]
            if not np.isfinite(load).all() or (dim == 2 and load[2] != 0):
                raise hou.NodeError(f"Use finite traction with zero Z in 2D on sideset #{tag}.")
            traction.append(dict(id=tag, value=list(load[:dim])))
        elif kind != "free":
            raise hou.NodeError(f"Choose a mechanical condition for sideset #{tag}.")
    if not use_points and len(targets) != 1:
        raise hou.NodeError("Mark exactly one free or loaded sideset as the measurement surface.")
    if not fixed or not any(any(b["value"]) for b in traction):
        raise hou.NodeError("Use a fixed sideset and a nonzero applied traction.")
    _check_anchors(mesh, ids, fixed, sim)
    bc = dict(rhs=[0.] * dim, dirichlet_boundary=fixed, neumann_boundary=traction)
    anchors = mesh["facets"][np.isin(ids, [b["id"] for b in fixed])]
    if use_points:
        return bc, None, None, set(anchors.ravel())
    measured = mesh["facets"][ids == targets[0]]
    if sim == "fit_shape" and np.intersect1d(measured, anchors).size:
        raise hou.NodeError("The moving sideset shares points with a fixed support. Separate them.")
    return bc, targets[0], measured, None


def _optimization_plan(node, mesh, rows, ids, sim):
    dim = mesh["dim"]
    if mesh["kind"] not in ("tri", "tet"):
        raise hou.NodeError("Optimization needs linear triangles or tetrahedra. Convert quads or hexes first.")
    if len(np.unique(mesh["points"], axis=0)) != len(mesh["points"]):
        raise hou.NodeError("Use distinct point coordinates for optimization. Check for coincident nodes.")
    shape = sim == "fit_shape"
    modulus = _finite(node, "shape_E" if shape else "fit_E", positive=True)
    nu = _finite(node, "fit_nu")
    if not -1 < nu < .5:
        raise hou.NodeError("Poisson Ratio must be greater than −1 and less than 0.5.")
    limit, threads = node.evalParm("fit_iterations"), node.evalParm("max_threads")
    if limit < 1 or threads < 0:
        raise hou.NodeError("Use at least one iteration and nonnegative Max Threads.")
    use_points = not shape and node.evalParm("measure_source") == "points"
    bc, surface, measured, anchors = _fit_boundary(mesh, rows, ids, sim, use_points)
    markers = axis = move = None
    if use_points:
        markers, tolerance = _marker_data(Path(node.evalParm("measurement_csv")), mesh, anchors)
        area = len(markers)
        target = math.sqrt(float(np.sum(markers[:, 4:]**2)) / len(markers))
        refined, count = mesh, 0
    else:
        target = _finite(node, "shape_target" if shape else "fit_target")
        if not target:
            raise hou.NodeError("Enter a nonzero signed displacement target in mesh units.")
        axis = ("x", "y", "z").index(node.evalParm("fit_axis"))
        move = ("x", "y", "z").index(node.evalParm("move_axis")) if shape else None
        if axis >= dim or (shape and move >= dim):
            raise hou.NodeError("Choose X or Y for the measurement and shape directions in 2D.")
        area = float(_surface_measure(mesh["points"], measured).sum())
        refined, count = _fit_mesh(mesh, measured, move)
    scale = target * target * area
    if not scale or not math.isfinite(scale) or not math.isfinite(1. / scale):
        raise hou.NodeError("Rescale the mesh and target to use practical units.")
    warnings = []
    if count:
        warnings.append(f"Subdivided {count:,} cells in the solver copy.")
    if shape:
        warnings.append("Inspect the rest mesh and residual.")
    state = {
        "geometry": [dict(mesh="domain.msh", volume_selection=1, surface_selection=[dict(file="sidesets.txt")])],
        "materials": dict(type="LinearElasticity", E=modulus, nu=nu, rho=1.),
        "space": dict(discr_order=1, advanced=dict(quadrature_order=4, n_boundary_samples=4, bc_method="sample")),
        "solver": dict(linear=dict(solver="Eigen::SparseLU"),
                       advanced=dict(characteristic_length=1., characteristic_force_density=1.)),
        "boundary_conditions": bc,
        "output": dict(directory="../output/", paraview=dict(file_name="trial.pvd", high_order_mesh=True,
                       volume=True, surface=False, fields=["solution"], options=dict(use_hdf5=False, nodes=False))),
    }
    if shape:
        parameters = "auto"
        mapping = dict(type="shape", state=0, composition=[], active_dimensions=[move],
                       active_geometry_nodes=dict(type="boundary", selection=[surface]))
    else:
        # A dimensionless variable prevents negative stiffnesses and keeps
        # L-BFGS steps independent of the user's choice of stress units.
        parameters = [dict(number=1, initial=[0.])]
        mapping = dict(type="elastic", state=0, composition=[
            dict(type="exp"), dict(type="scale", value=modulus), {"type": "append-values", "values": [nu]},
            dict(type="E-nu-to-lambda-mu", is_volume=dim == 3), dict(type="per-body-to-per-elem", state=0)])
    if use_points:
        objective = dict(type="node-target", state=0, weight=.5 / scale, target_data_path="target.txt",
                         tolerance=tolerance)
    else:
        objective = dict(type="displacement-target", state=0, weight=1. / scale, surface_selection=[surface],
                         target_displacement=[target if i == axis else 0. for i in range(dim)],
                         active_dimension=[i == axis for i in range(dim)])
    log = {"level": node.parm("log_level").evalAsString()}
    if node.evalParm("write_log"):
        log["path"] = "../output/log.txt"
    nonlinear = dict(solver="L-BFGS", max_iterations=limit, grad_norm_tol=1.e-8, first_grad_norm_tol=1.e-10,
                     rel_grad_norm_tol=0., norm_type="Euclidean",
                     line_search=dict(method="Backtracking", use_grad_norm_tol=0.))
    data = dict(states=[dict(path="state.json")], parameters=parameters, variable_to_simulation=[mapping],
                functionals=[objective], solver=dict(max_threads=threads, nonlinear=nonlinear,
                                                      advanced=dict(characteristic_length=1.)),
                output=dict(directory="../output/", save_frequency=1, solution="../output/variables.txt", log=log))
    fit = dict(E=modulus, nu=nu, target=target, axis=axis, move=move, surface=surface, area=area,
               marker_count=len(markers) if use_points else 0, subdivided=count, original_points=len(mesh["points"]))
    json.dumps([state, data, fit], allow_nan=False)
    return dict(data=data, state=state, mesh=refined, original=mesh, fit=fit, rows=rows, ids=ids,
                warnings=warnings, simulation=sim, markers=markers)
