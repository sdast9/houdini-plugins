"""Full-domain result samples for 2D and 3D, independent of the viewport mesh."""


def _sample_columns(mesh, data, name, values, component):
    n = len(values)
    fields = [(key, data[key].reshape(n, -1)) for key in _RESULT_LABELS if key in data]
    width = data[name].reshape(n, -1).shape[1]
    suffix = "" if width == 1 else "_" + ("magnitude" if component == "auto" or width != 3 else component)
    header = ["sample", "step", "time", "x", "y", "z", f"display_{name}{suffix}"]
    arrays = [mesh["points"], values]
    for key, field in fields:
        if field.shape[1] == 1:
            header.append(key)
        elif field.shape[1] == 3:
            header.extend(f"{key}_{c}" for c in "xyz")
        else:
            # Tensor columns retain the VTU component ordering.
            header.extend(f"{key}_{i}" for i in range(field.shape[1]))
        arrays.append(field)
    return header, arrays


def _new_sample_file(folder, step):
    folder.mkdir(parents=True, exist_ok=True)
    for i in itertools.count(1):
        suffix = "" if i == 1 else f"_{i}"
        path = folder / f"step_{step:06d}{suffix}.csv"
        try:
            return path, path.open("x", encoding="utf-8", newline="")
        except FileExistsError:
            continue


def export_samples(kwargs):
    node = kwargs["node"]
    try:
        clear_caches()
        _input_digest.cache_clear()
        sim, mesh, data, name, values, step, at_time = _result_frame(node)
        header, arrays = _sample_columns(mesh, data, name, values, node.evalParm("component"))
        if sim in _OPT:
            header[1:3] = ["iteration", "E"]
            at_time = _read_json(_folder(node) / "output" / "optimization.json")["history"][step]["E"]
        path, stream = _new_sample_file(_folder(node) / "exports", step)
        try:
            with stream:
                stream.write(",".join(header)+"\n")
                for start in range(0, len(values), 32768):
                    stop = min(start+32768, len(values))
                    leading = (np.arange(start, stop), np.full(stop-start, step),
                               np.full(stop-start, at_time))
                    rows = np.column_stack((*leading, *(a[start:stop] for a in arrays)))
                    np.savetxt(stream, rows, delimiter=",", fmt="%.17g")
        except Exception:
            # Only remove the incomplete CSV we just created exclusively.
            path.unlink(missing_ok=True)
            raise
        label = "iteration" if sim in _OPT else "step"
        text = f"{len(values):,} samples  ·  {name}  ·  {label} {step}\n{path}"
        node.parm("csv_status").set(text)
        _status(text)
        return str(path)
    except _RESULTS_ERRORS as exc:
        node.parm("csv_status").set(_diagnostic(exc))
        _message(str(exc))
        return None
