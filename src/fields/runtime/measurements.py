"""Point-wise material calibration from mesh-local displacement vectors."""
import csv

_MARKER_HEADER = ("point", "x", "y", "z", "ux", "uy", "uz")


def measurement_template(kwargs):
    node = kwargs["node"]
    try:
        mesh = domain(node)
        if mesh["kind"] not in ("tri", "tet"):
            raise hou.NodeError("Use triangles or tetrahedra for measured displacements.")
        folder = _folder(node) / "measurements"
        folder.mkdir(parents=True, exist_ok=True)
        for i in itertools.count(1):
            path = folder / ("points.csv" if i == 1 else f"points_{i}.csv")
            try:
                with path.open("x", encoding="utf-8", newline="") as handle:
                    writer = csv.writer(handle)
                    writer.writerow(_MARKER_HEADER)
                    for index, p in enumerate(mesh["points"]):
                        writer.writerow((index, *[f"{v:.17g}" for v in p], "", "", ""))
                break
            except FileExistsError:
                continue
        node.parm("measurement_csv").set(portable_path(node, str(path)))
        _status(f"Enter measured displacements in {path}. Leave unmeasured rows blank.")
        return str(path)
    except _INPUT_ERRORS as exc:
        _message(str(exc))
        return None


def _marker_data(path, mesh, fixed):
    if not path.is_file():
        raise hou.NodeError("Create a measurement template or select a CSV on Physics.")
    points, dim = mesh["points"], mesh["dim"]
    scale = float(np.abs(points).max())
    tolerance = 64 * np.finfo(np.float64).eps * scale
    markers, seen = [], set()
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle, strict=True)
            if tuple(next(reader, [])) != _MARKER_HEADER:
                raise hou.NodeError("Use the measurement template header point,x,y,z,ux,uy,uz.")
            for row in reader:
                if not row or not any(v.strip() for v in row):
                    continue
                tag = f"Measurement row {reader.line_num}"
                row = [v.strip() for v in row]
                if len(row) != 7 or not row[0].isdecimal() or int(row[0]) >= len(points):
                    raise hou.NodeError(f"{tag} needs seven columns and a valid zero-based point number.")
                index = int(row[0])
                if index in seen:
                    raise hou.NodeError(f"{tag} repeats point {index}. Use one measurement per point.")
                seen.add(index)
                try:
                    rest = np.array(row[1:4], dtype=float)
                    if not np.allclose(rest, points[index], rtol=0., atol=tolerance):
                        raise hou.NodeError(f"{tag} does not match rest point {index}. Check the input mesh.")
                    if not any(row[4:]):
                        continue
                    if index in fixed:
                        raise hou.NodeError(f"{tag} uses a fixed support. Clear its displacement cells.")
                    if dim == 2 and not row[6]:
                        row[6] = "0"
                    u = np.array(row[4:], dtype=float)
                except ValueError as exc:
                    raise hou.NodeError(f"{tag} needs numeric coordinates and a complete displacement vector.") from exc
                if not np.isfinite(u).all() or (dim == 2 and u[2] != 0):
                    raise hou.NodeError(f"{tag} needs finite displacement components with zero Z in 2D.")
                markers.append((index, *points[index], *u))
    except csv.Error as exc:
        raise hou.NodeError(f"Cannot parse the measurement CSV. {exc}") from exc
    if not markers:
        raise hou.NodeError("Fill in one or more measured displacement vectors. Leave other rows blank.")
    markers = np.array(markers, dtype=np.float64)
    rest, motion = markers[:, 1:4], markers[:, 4:]
    if not np.any(motion):
        raise hou.NodeError("At least one measured displacement must be nonzero.")
    # NodeTargetForm searches by coordinates and accepts the first match.
    # Use exact mesh coordinates in the native file and make the search
    # radius smaller than any positive separation in any coordinate.
    gaps = [np.diff(np.unique(points[:, i])) for i in range(dim)]
    tolerance = min(tolerance, min(float(g.min()) for g in gaps if g.size) / 4)
    roundoff = np.max(np.abs(((rest + motion) - rest) - motion), axis=1)
    if tolerance <= 0 or np.any(roundoff > 1.e-6 * np.max(np.abs(motion), axis=1)):
        raise hou.NodeError("Rescale or recenter the mesh. Point positions cannot resolve the measurements.")
    return markers, tolerance


def _write_markers(stage, markers, dim):
    np.savetxt(stage / "measurements.csv", markers, delimiter=",", header=",".join(_MARKER_HEADER),
               fmt=["%d"] + ["%.17g"]*6, comments="")
    rest, u = markers[:, 1:1+dim], markers[:, 4:4+dim]
    # Native node-target takes rest positions followed by loaded positions.
    np.savetxt(stage / "target.txt", np.hstack((rest, rest + u)), fmt="%.17g")


def _marker_stats(u, markers, fit):
    prediction = u[markers[:, 0].astype(np.int64)]
    data = markers[:, 4:]
    diff = prediction - data

    def inner(a, b):
        return float(np.sum(a*b)/len(a))

    q = inner(prediction, prediction)
    rms = math.sqrt(inner(diff, diff))
    ratio = rms / fit["target"]
    return dict(mean_square=q, rms=rms, relative_rms=ratio, objective=.5*ratio**2,
                cross=inner(prediction, data), peak_error=float(np.linalg.norm(diff, axis=1).max()))
