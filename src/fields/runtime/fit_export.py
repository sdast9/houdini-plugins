"""Save an ordinary forward solve on the original mesh connectivity."""


def _fitted_domain(src, record, entries):
    points, cells, _ = _fit_geometry(src, record)
    kind, fit = record["cells"], record["fit"]
    if record["simulation"] == "fit_shape":
        first = read_mesh_cached(_volume_file(entries[0][1], 0))
        index, _ = _fit_index(points, cells, first, kind)
        last = read_mesh_cached(_volume_file(entries[-1][1], len(entries)-1))
        points = last["points"][index]
    if fit["subdivided"]:
        original = read_msh(str(src / "original.msh"))
        cells = original["cells"][kind]["corners"]
        points = points[:fit["original_points"]]
        if len(points) != len(original["points"]):
            raise hou.NodeError("The original rest mesh cannot be recovered.")
    if _orient(points, kind, cells.copy())[0]:
        raise hou.NodeError("The fitted model contains inverted cells on the original topology.")
    table = np.loadtxt(src / "sidesets.txt", dtype=np.int64, ndmin=2)
    return dict(points=points, cells=cells, kind=kind, facets=table[:, 1:]), table[:, 0]


def export_fit(kwargs):
    node = kwargs["node"]
    try:
        clear_caches()
        sim, _, entries = _result_context(node, make_collection=True)
        if sim not in _OPT:
            raise hou.NodeError("Open a completed optimization first.")
        root = _folder(node)
        src, dst = root / "input", root / "exports"
        record = _read_json(src / _RECORD)
        summary = _read_json(root / "output" / "optimization.json")
        history = summary["history"]
        mesh, ids = _fitted_domain(src, record, entries)
        state = _read_json(src / "state.json")
        state["materials"]["E"] = history[-1]["E"]
        state["output"]["paraview"]["file_name"] = "../output/fields.pvd"
        dst.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".fitted-", dir=dst) as temp:
            stage = Path(temp) / "case"
            target = stage / "input"
            target.mkdir(parents=True)
            (stage / "output").mkdir()
            write_domain(mesh, target, ids)
            (target / "params.json").write_text(json.dumps(state, allow_nan=False, indent=2) + "\n",
                                                encoding="utf-8")
            with (stage / "history.csv").open("x", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(history[0]))
                writer.writeheader()
                writer.writerows(history)
            (stage / "fit.json").write_text(json.dumps(dict(simulation=sim, settings=record["fit"],
                 final=history[-1], linear_estimate=summary["linear_estimate"]), indent=2, allow_nan=False)
                 + "\n", encoding="utf-8")
            for i in itertools.count(1):
                path = dst / ("fitted" if i == 1 else f"fitted_{i}")
                if not path.exists() and not path.is_symlink():
                    stage.rename(path)
                    break
        params = path / "input" / "params.json"
        text = f"Forward model at iteration {len(history)-1}\n{params}"
        node.parm("fit_export_status").set(text)
        _status(text)
        return str(params)
    except _RESULTS_ERRORS as exc:
        node.parm("fit_export_status").set(_diagnostic(exc))
        _message(str(exc))
        return None
