"""Point bookmarks stored with the HIP. One streaming pass for all saved points."""

_SAVED_POINT_KEY = "readpvd_saved_points_v1"


def _saved_points(node):
    try:
        data = json.loads(node.userData(_SAVED_POINT_KEY) or "[]")
        if isinstance(data, list) and all(isinstance(r, dict) and
                {"id", "name", "point", "block", "mesh", "body", "position"} <= r.keys()
                for r in data):
            return data
    except (TypeError, ValueError, RecursionError):
        pass
    raise ValueError("Saved point data is unreadable. Reopen the saved node.")


def saved_probe_menu(kwargs):
    try:
        return [token for r in _saved_points(kwargs["node"]) for token in
                (r["id"], f"{r['name']}  •  {r['block']}  •  {r['point']}")]
    except ValueError:
        return []


def _probe_note(node, text):
    node.parm("probe_history_status").set(text)
    if hou.isUIAvailable():
        hou.ui.setStatusMessage(text, hou.severityType.Message)


def _saved_mesh(node):
    path = node.evalParm("PVD_file")
    step = max(0, min(entry_index(node), len(read_pvd(path)) - 1))
    if step < _readback_first(path):
        raise ValueError("Select a step after the restart.")
    block = _source_block_token(node)
    mesh = load_block(path, step, block, fallback=False)
    if mesh is None:
        raise ValueError(f"{block} is unavailable at step {step}.")
    return block, mesh


def save_point(kwargs):
    node = kwargs["node"]
    try:
        number = int(node.evalParm("probe_point"))
        if number < 0:
            raise ValueError("Pick a point or enter its original point number first.")
        block, mesh = _saved_mesh(node)
        if number >= len(mesh["points"]):
            raise ValueError(f"Point {number} is outside the current {block} block.")
        records = _saved_points(node)
        label = " ".join(node.evalParm("probe_label").split()) or f"{block} {number}"
        if any(r["name"] == label and r["block"] == block for r in records):
            raise ValueError("That name is in use in this block. Choose another name.")
        body = mesh["point_data"].get("body_ids")
        token = "p" + str(max((int(r["id"][1:]) for r in records), default=0) + 1)
        record = dict(id=token, name=label, point=number, block=block, mesh=_mesh_identity(mesh),
                      body=None if body is None else int(np.asarray(body[number]).reshape(-1)[0]),
                      position=np.asarray(mesh["points"][number]).tolist())
        node.setUserData(_SAVED_POINT_KEY, json.dumps(records + [record], allow_nan=False))
        node.parm("saved_probe").set(token)
        _probe_note(node, f"Saved {label} at {block} point {number}.")
        return record
    except (ValueError, OSError, ET.ParseError, VtuParseError, hou.Error) as exc:
        _probe_note(node, str(exc))


def _chosen_point(node):
    token = node.evalParm("saved_probe")
    for r in _saved_points(node):
        if r["id"] == token:
            return r
    raise ValueError("Choose a saved point first.")


def remove_point(kwargs):
    node = kwargs["node"]
    try:
        chosen = _chosen_point(node)
        records = [r for r in _saved_points(node) if r["id"] != chosen["id"]]
        node.setUserData(_SAVED_POINT_KEY, json.dumps(records))
        node.parm("saved_probe").set(records[0]["id"] if records else "")
        _probe_note(node, f"Removed {chosen['name']}.")
    except (ValueError, hou.Error) as exc:
        _probe_note(node, str(exc))


def recall_point(kwargs):
    node = kwargs["node"]
    try:
        record = _chosen_point(node)
        block, mesh = _saved_mesh(node)
        if block != record["block"]:
            raise ValueError(f"Select {record['block']} as the Source Block first.")
        if record["mesh"] != _mesh_identity(mesh):
            raise ValueError("The ordered mesh or IDs changed. This point cannot be matched.")
        text = probe_point(node, record["point"])
        if not text:
            raise ValueError("The saved point is hidden. Check Visible Bodies.")
        _probe_note(node, f"Showing {record['name']} at {block} point {record['point']}.")
        return text
    except (ValueError, OSError, ET.ParseError, VtuParseError, hou.Error) as exc:
        _probe_note(node, str(exc))


def _probe_series_values(node, path, step, block, mesh, field, reduction, mode):
    """Current and reference reductions, unsmoothed change and final display value."""
    smooth = bool(node.evalParm("smooth_field")) and field != "sidesets"
    when = read_pvd(path)[step][0]
    raw = _scan_reduced(node, mesh, field, reduction)
    if raw is None:
        raise ComparisonError(f"Missing {field}.")
    other, stamp, index, reference, change, compared_units = "", None, None, None, None, ""
    shown = raw
    if mode:
        try:
            if _linked(node):
                other = node.evalParm("reference_pvd").strip()
                raw, reference, index, when, stamp, compared_units = _linked_values(
                    node, path, step, block, mesh, field, reduction)
            else:
                other = path
                index = frame_step(node, node.evalParm("reference_frame"))
                stamp = read_pvd(path)[index][0]
                topo, reference = _reference_reduced(node, path, block, field, reduction)
                if reference is None or topo != mesh["topo_key"] or index < _readback_first(path):
                    raise ComparisonError("Unmatched reference frame.")
            change = shown = _apply_reference(raw, reference, mode)
        except (OSError, ET.ParseError, VtuParseError, ValueError, KeyError, IndexError) as exc:
            return raw, None, None, None, other, None, None, "", str(exc)
    elif smooth:
        continuous = _scan_reduced(node, mesh, field + "_avg", reduction)
        if continuous is not None:
            shown = continuous
    if smooth:
        inverse = _coincidence_inverse(mesh["points"], mesh["point_data"].get("body_ids"))
        shown = _nodal_average(shown, inverse)
    return raw, reference, change, shown, other, index, stamp, compared_units, ""


def _probe_cell(value):
    # Spreadsheet viewers may treat a file-supplied label as a formula.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _probe_number(values, number):
    if values is not None and math.isfinite(float(values[number])):
        return float(values[number])
    return None


def _write_probe_history(node, path, output):
    import csv
    import tempfile
    block = _source_block_token(node)
    records = [r for r in _saved_points(node) if r["block"] == block]
    if not records:
        raise ValueError(f"Save points in {block} first.")
    entries = read_pvd(path)
    field = node.evalParm("color_attrib")
    reduction = _menu_token(node, "color_reduction")
    mode = _menu_token(node, "reference_mode") if node.evalParm("reference_enable") else ""
    first = _readback_first(path)
    if not entries or not field:
        raise ValueError("Load a result and select a numerical field.")
    valid = 0
    available = 0
    total = len(entries) * len(records)
    directory = os.path.dirname(output)
    unit_label = node.evalParm("field_units").strip()
    units = _result_units(path)
    with tempfile.TemporaryDirectory(dir=directory) as stage, _progress("Probe histories") as op:
        before = _linked_range_inputs(node, path, len(entries), op, 0.)
        temp = os.path.join(stage, "probes.csv")
        with open(temp, "w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("name", "block", "point_id", "body_id", "rest_x", "rest_y", "rest_z",
                             "step", "time", "time_unit", "field", "reduction", "field_label_units",
                             "current", "reference", "change", "comparison", "displayed", "smoothed",
                             "reference_step", "reference_time", "time_gap", "status", "primary_pvd",
                             "reference_pvd", "mesh_identity", "comparison_units"))
            for step, (when, _) in enumerate(entries):
                op.updateLongProgress(.05 + .90 * step / len(entries), f"Step {step + 1} of {len(entries)}")
                identity = None
                try:
                    if step < first:
                        raise ComparisonError("Before restart")
                    mesh = load_block(path, step, block, fallback=False)
                    if mesh is None:
                        raise ComparisonError(f"Missing {block} block")
                    identity = _mesh_identity(mesh)
                    raw, base, change, shown, other, index, stamp, compared_units, note = _probe_series_values(
                        node, path, step, block, mesh, field, reduction, mode)
                except (OSError, ET.ParseError, VtuParseError, ValueError, KeyError, IndexError) as exc:
                    identity = None
                    note = str(exc)
                    other, index, stamp, compared_units = "", None, None, ""
                for record in records:
                    point = record["point"]
                    status = note
                    numbers = (None,) * 4
                    if identity is not None and identity == record["mesh"]:
                        numbers = tuple(_probe_number(v, point) for v in (raw, base, change, shown))
                        available += int(numbers[0] is not None)
                        valid += int(numbers[3] is not None)
                        if numbers[3] is None and shown is not None:
                            status = "Undefined value"
                    elif identity is not None:
                        status = "Ordered mesh or IDs changed"
                    row = (record["name"], block, point, record["body"], *record["position"],
                           step, when, units[2] if units else "", field, reduction, unit_label,
                           *numbers[:3], mode, numbers[3], int(bool(node.evalParm("smooth_field")) and field != "sidesets"),
                           index, stamp, abs(when - stamp) if stamp is not None else None,
                           status or "OK", os.path.abspath(path), os.path.abspath(other) if other else "",
                           record["mesh"], compared_units)
                    writer.writerow([_probe_cell(v) for v in row])
        if not available or (mode and not valid):
            raise ValueError("No matching samples. Check the mesh, time and units. Prior file kept.")
        if before != _linked_range_inputs(node, path, len(entries), op, .95):
            raise ValueError("The results changed during export. Refresh and try again.")
        os.replace(temp, output)
    return valid, total


def export_probe_history(kwargs):
    node = kwargs["node"]
    path = node.evalParm("PVD_file").strip()
    try:
        if not path or not os.path.isfile(path):
            raise ValueError("Load a PVD file first.")
        output = os.path.abspath(node.evalParm("probe_history_path").strip()
                                 or os.path.join(os.path.dirname(path), "probe_history.csv"))
        if (not output.lower().endswith(".csv") or os.path.basename(output).lower() == FORCE_CSV
                or os.path.isdir(output)):
            raise ValueError("Choose a new .csv filename for the probe histories.")
        valid, total = _write_probe_history(node, path, output)
        _probe_note(node, f"{valid:,} of {total:,} displayed values written. Gaps are blank. {output}")
        return output
    except hou.OperationInterrupted:
        _probe_note(node, "Cancelled. Prior file kept.")
    except (OSError, ValueError, ET.ParseError, VtuParseError, hou.Error) as exc:
        _probe_note(node, str(exc))
