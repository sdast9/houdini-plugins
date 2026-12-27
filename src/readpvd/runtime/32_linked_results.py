"""Paired results. No extrapolated values, remeshing guesses or implicit conversions."""

class ComparisonError(ValueError):
    pass


def _linked(node):
    return bool(node.evalParm("reference_enable") and _menu_token(node, "reference_source") == "result")


def _result_units(path):
    manifest = run_manifest(path) or {}
    metadata = manifest.get("input")
    units = metadata.get("units") if isinstance(metadata, dict) else None
    if not units and not manifest:
        units = (run_params(path) or {}).get("units")
    if isinstance(units, dict) and units.get("length"):
        return tuple(str(units.get(name) or default) for name, default in
                     (("length", "m"), ("mass", "kg"), ("time", "s")))
    return None


def _comparison_units(node, path, other):
    a, b = _result_units(path), _result_units(other)
    if a and b and a != b:
        raise ComparisonError(f"Different unit systems ({', '.join(a)} vs {', '.join(b)}). "
                              "Use results in the same units.")
    if a and b:
        return ", ".join(a)
    if not node.evalParm("reference_assume_units"):
        raise ComparisonError("Units missing. Check both runs, then confirm their units match.")
    return "units confirmed by user"


def _linked_time(entries, when, match, gap):
    """Return a unique time match. Never use an index as a time."""
    if not entries:
        raise ComparisonError("The reference collection is empty.")
    if not math.isfinite(when) or not math.isfinite(gap) or gap < 0:
        raise ComparisonError("Use a finite time and a nonnegative time gap.")
    i = bisect.bisect_left(entries, (when,))
    nearby = [j for j in (i - 1, i) if 0 <= j < len(entries)]
    idx = min(nearby, key=lambda j: abs(entries[j][0] - when))
    stamp = entries[idx][0]
    tolerance = 8 * max(math.ulp(float(when)), math.ulp(float(stamp)))
    distance = abs(stamp - when)
    limit = gap if match == "nearest" else 0.
    if distance > limit + tolerance:
        raise ComparisonError(f"No match for t = {when:.9g}. Nearest gap {distance:.9g} "
                              f"exceeds {limit:.9g}.")
    if any(0 <= j < len(entries) and
           abs(abs(entries[j][0] - when) - distance) <= tolerance for j in (idx - 1, idx + 1)):
        raise ComparisonError(f"Ambiguous reference time at t = {when:.9g}. "
                              "Check duplicate or equally near samples.")
    return idx


def _linked_target(node, path, step):
    other = node.evalParm("reference_pvd").strip()
    if not other or not os.path.isfile(other):
        raise ComparisonError("Choose an existing reference PVD file.")
    if os.path.samefile(path, other):
        raise ComparisonError("Select a different run or use Frame in This Run.")
    entries, targets = read_pvd(path), read_pvd(other)
    if not entries or step < _readback_first(path) or step >= len(entries):
        raise ComparisonError("This primary step is unavailable.")
    when = entries[step][0]
    if any(0 <= j < len(entries) and entries[j][0] == when for j in (step - 1, step + 1)):
        raise ComparisonError(f"The primary PVD has duplicate times at t = {when:.9g}.")
    units = _comparison_units(node, path, other)
    idx = _linked_time(targets, when, _menu_token(node, "reference_match"),
                       float(node.evalParm("reference_gap")))
    if idx < _readback_first(other):
        raise ComparisonError("The matching reference step precedes its restart.")
    return other, idx, when, targets[idx][0], units


_COMPARISON_IDS = ("body_ids", "node_id", "node_ids", "point_ids", "point_id",
                   "vtkOriginalPointIds", "GlobalNodeId", "GlobalNodeIds",
                   "element_ids", "element_id", "vtkOriginalCellIds", "GlobalElementId")


def _mesh_identity(mesh):
    """Include all connectivity, ordered rest positions and available entity IDs."""
    digest = hashlib.blake2b(digest_size=20)
    digest.update(mesh["topo_key"].encode("ascii"))

    def add(name, raw):
        array = np.asarray(raw)
        if array.dtype.kind in "iu":
            values = np.ascontiguousarray(array, dtype="<i8")
        else:
            values = np.ascontiguousarray(array, dtype="<f8")
            if not np.isfinite(values).all():
                raise ComparisonError(f"Nonfinite coordinates or IDs in {name}.")
        digest.update(repr((name, values.shape, values.dtype.str)).encode("ascii"))
        digest.update(values)

    add("points", mesh["points"])
    for name in _COMPARISON_IDS:
        if name in mesh["point_data"]:
            add(name, mesh["point_data"][name])
        for family, array in sorted(mesh.get("cell_data", {}).get(name, {}).items()):
            add(name + "/" + family, array)
    return digest.hexdigest()


def _linked_values(node, path, step, block, mesh, field, reduction):
    other, index, when, stamp, units = _linked_target(node, path, step)
    reference = load_block(other, index, block, fallback=False)
    if reference is None:
        raise ComparisonError(f"No {block} block at reference step {index}.")
    if (mesh["topo_key"] != reference["topo_key"]
            or _mesh_identity(mesh) != _mesh_identity(reference)):
        raise ComparisonError("Connectivity, point order, rest positions or IDs differ. "
                              "Use corresponding meshes without remeshing.")
    if field in _COMPARISON_IDS or field == "sidesets":
        raise ComparisonError("Identifiers are categories. Select a numerical field.")
    a, b = _mesh_field(mesh, field), _mesh_field(reference, field)
    if a is None or b is None:
        raise ComparisonError(f"Both {block} blocks need the field '{field}'.")
    if np.shape(a) != np.shape(b) or len(a) != len(mesh["points"]):
        raise ComparisonError(f"Different component counts or value locations for '{field}'.")
    primary = _reduce_array(a, reduction)
    base = _reduce_array(b, reduction)
    if primary.shape != (len(mesh["points"]),) or base.shape != primary.shape:
        raise ComparisonError("Choose a field with a supported scalar reduction.")
    return primary, base, index, when, stamp, units


def _comparison_source_key(node, path):
    if not _linked(node):
        return None
    other = node.evalParm("reference_pvd").strip()
    return (other, _maybe_file_key(other), _menu_token(node, "reference_match"),
            node.evalParm("reference_gap"), bool(node.evalParm("reference_assume_units")),
            _result_units(path), _result_units(other) if other else None,
            _readback_first(path), _readback_first(other) if other else None)


def _comparison_frame_key(node, path, step):
    primary = _frame_signature(path, step)
    if not _linked(node):
        return primary
    try:
        other, index, _, _, _ = _linked_target(node, path, step)
        ref = _frame_signature(other, index)
    except (ValueError, OSError, ET.ParseError, VtuParseError) as exc:
        ref = str(exc)
    return primary, _comparison_source_key(node, path), ref


def _linked_range_inputs(node, path, count, progress, start):
    current = _range_inputs(path, count, progress, start)
    if not _linked(node):
        return current
    other = node.evalParm("reference_pvd").strip()
    if not other or not os.path.isfile(other):
        raise VtuParseError("Choose a reference PVD before fitting the range.")
    return current, _comparison_source_key(node, path), _range_inputs(
        other, len(read_pvd(other)), progress, start)


def _cook_linked(node, geo, path, step, block, mesh, field, reduction):
    count = geo.intrinsicValue("pointcount")
    try:
        if mesh is None or len(mesh["points"]) != count or geo.findPointAttrib(field) is None:
            raise ComparisonError(f"Current field '{field}' is unavailable.")
        a, b, index, when, stamp, units = _linked_values(
            node, path, step, block, mesh, field, reduction)
        mode = _menu_token(node, "reference_mode")
        delta = _apply_reference(a, b, mode)
        note = (f"{block}  •  {field}  •  {mode}  •  {units}\n"
                f"Step {step} at {when:.9g} vs reference {index} at {stamp:.9g} "
                f"(gap {abs(when-stamp):.6g}).")
        unknown = int(np.count_nonzero(~np.isfinite(delta)))
        if unknown:
            note += f" {unknown:,} undefined values."
        for name, values in (("readpvd_current_value", a), ("readpvd_reference_value", b)):
            geo.addAttrib(hou.attribType.Point, name, 0., create_local_variable=False)
            _set_floats(geo.setPointFloatAttribValuesFromString, name, values)
        for name, value in (("readpvd_reference_step", int(index)),
                            ("readpvd_reference_time", float(stamp))):
            geo.addAttrib(hou.attribType.Global, name, value, create_local_variable=False)
            geo.setGlobalAttribValue(name, value)
    except (OSError, ET.ParseError, VtuParseError, ValueError, IndexError, KeyError,
            TypeError, OverflowError) as exc:
        note = f"No comparison. {exc}"
        # Never present raw current values under a difference or percent legend.
        delta = np.full(count, np.nan, dtype=np.float64)
    geo.addAttrib(hou.attribType.Point, "reference_comparison", 0., create_local_variable=False)
    _set_floats(geo.setPointFloatAttribValuesFromString, "reference_comparison", delta)
    _reference_note(geo, note)
