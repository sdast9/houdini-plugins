"""Bind names to the completed run, its selected PVD and the actual Volume bytes.

Only the optional portable format requires hashes. Playback inspects the small
record once, force analysis verifies the VTM and Volume files it consumes.
Unbound restarts retain ordinary raw preview but cannot borrow adjacent names.
"""

_BINDINGS = OrderedDict()
_VERIFIED_DIGESTS = OrderedDict()
_READBACK_NAME = "houdini-readback.json"


def _maybe_file_key(path):
    try:
        return _file_key(path)
    except OSError:
        return None


def _bound_name(directory, name):
    if (not isinstance(name, str) or not name or name in (".", "..")
            or "/" in name or "\\" in name or ":" in name or "\0" in name):
        raise ValueError("Expected a file in the result folder.")
    return os.path.join(directory, name)


def _verified_file(path, descriptor):
    if os.path.basename(path) != descriptor["file"] or os.path.islink(path):
        raise ValueError(f"Expected the original {descriptor['file']} in this folder.")
    key = _file_key(path)
    if key not in _VERIFIED_DIGESTS:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(2 << 20), b""):
                digest.update(chunk)
        if _file_key(path) != key:
            raise ValueError(f"{os.path.basename(path)} changed while reading it.")
        _VERIFIED_DIGESTS[key] = digest.hexdigest()
        while len(_VERIFIED_DIGESTS) > 8192:
            _VERIFIED_DIGESTS.popitem(last=False)
    _VERIFIED_DIGESTS.move_to_end(key)
    if _VERIFIED_DIGESTS[key] != descriptor["sha256"]:
        raise ValueError(f"{os.path.basename(path)} differs from the completed run.")
    return key + (descriptor["sha256"],)


def _checkpoint_input(data):
    return bool(((data.get("input") or {}).get("checkpoint") or {}).get("path"))


def _binding_from_disk(path, manifest_file, receipt_file, params_file, key):
    manifest = run_manifest(path)
    if manifest is None and os.path.isfile(manifest_file):
        raise ValueError("The run manifest is unreadable.")
    manifest = manifest or {}
    inputs = manifest.get("input") or {}
    effective = inputs.get("effective") or {}
    link = manifest.get("houdini_readback")
    resumed = (_checkpoint_input(effective) or any(
        r.get("pointer") == "/input/checkpoint/path"
        for r in inputs.get("referenced_files", []) if isinstance(r, dict)))
    requested = (manifest.get("producer") or {}).get("houdini_measurements_sha256")
    if not link:
        # A previous manifest may still exist while inputs are being replaced.
        # Do not let an older ordinary run reattach its labels to a restart.
        if os.path.isfile(params_file):
            with open(params_file, encoding="utf-8") as handle:
                params = json.load(handle)
            resumed = resumed or _checkpoint_input(params)
            requested = requested or (params.get("provenance") or {}).get("houdini_measurements_sha256")
        if resumed or requested or (not manifest and os.path.isfile(receipt_file)):
            raise ValueError("No matching completed measurement record. For a new run, enable "
                             "Keep Measurements in Checkpoints and copy the full output folder.")
        return None
    completion = manifest.get("completion") or {}
    if (manifest.get("schema") != "polyfem.run-manifest" or not manifest.get("run_id")
            or completion.get("status") != "completed" or completion.get("exit_status") != 0):
        raise ValueError("Wait for the matching solve to complete.")
    if link["file"] != _READBACK_NAME or os.path.islink(receipt_file) or os.path.islink(manifest_file):
        raise ValueError("Keep the local readback and manifest files beside the PVD.")
    with open(receipt_file, "rb") as handle:
        receipt = handle.read()
    if hashlib.sha256(receipt).hexdigest() != link["sha256"]:
        raise ValueError("The readback file does not match the run manifest.")
    proof = json.loads(receipt)
    if (proof.get("schema") != "polyfem-houdini-readback" or proof.get("version") != 1
            or proof["run_id"] != manifest["run_id"]):
        raise ValueError("The measurements belong to another run.")
    if hashlib.sha256(proof["scene_record"].encode("utf-8")).hexdigest() != proof["scene_sha256"]:
        raise ValueError("The saved measurement record has changed.")
    checkpoint = proof["checkpoint"]
    if (resumed != isinstance(checkpoint, dict) or (not resumed and requested != proof["scene_sha256"])):
        raise ValueError("The measurement source does not match this run.")
    record = json.loads(proof["scene_record"])
    if (record["schema"] != SCENE_RECORD_SCHEMA or record["version"] != 1
            or not isinstance(record.get("force_sets"), list)
            or not isinstance(record.get("timeline"), dict)):
        raise ValueError("Unsupported measurement format.")
    output = effective["output"]["paraview"]
    filename = os.path.basename(output["file_name"].replace("\\", "/"))
    if os.path.basename(path) != filename:
        raise ValueError(f"The completed run wrote {filename}. Select that collection.")
    _verified_file(path, proof["collection"])
    entries = read_pvd(path)
    skip = int(output.get("skip_frame", 1))
    first_index = int(checkpoint["output_index"]) if resumed else 0
    if skip < 1 or first_index < 0:
        raise ValueError("Invalid output step mapping.")
    first = (first_index + skip - 1) // skip
    frames = proof["frames"]
    if first >= len(entries) or set(frames) != {
            str(i * skip) for i in range(first, len(entries))}:
        raise ValueError("The saved frame list differs from the selected collection.")
    directory = os.path.dirname(path)
    pairs = {}
    for step in range(first, len(entries)):
        pair = frames[str(step * skip)]
        vtm = _bound_name(directory, pair["vtm"]["file"])
        volume = _bound_name(directory, pair["volume"]["file"])
        if os.path.abspath(entries[step][1]) != vtm:
            raise ValueError(f"The collection points to another file at step {step}.")
        pairs[step] = (vtm, volume, pair)
    return dict(key=key, record=record, first=first, pairs=pairs,
                resumed=resumed, run_id=manifest["run_id"])


def _measurement_binding(path):
    if not path:
        return None
    path = os.path.abspath(path)
    directory = os.path.dirname(path)
    manifest = os.path.join(directory, "run-manifest.json")
    receipt = os.path.join(directory, _READBACK_NAME)
    params = os.path.join(os.path.dirname(directory), "input", "params.json")
    key = (path,) + tuple(_maybe_file_key(p) for p in (path, manifest, receipt, params))
    if key in _BINDINGS:
        _BINDINGS.move_to_end(key)
        return _BINDINGS[key]
    try:
        result = _binding_from_disk(path, manifest, receipt, params, key)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError,
            RecursionError, ET.ParseError, VtuParseError) as exc:
        result = {"error": f"Named measurements unavailable. {exc}", "key": key}
    _BINDINGS[key] = result
    while len(_BINDINGS) > 8:
        _BINDINGS.popitem(last=False)
    return result


def _readback_first(path):
    return (_measurement_binding(path) or {}).get("first", 0)


def _force_record_key(path):
    binding = _measurement_binding(path)
    if binding is None:
        return _file_key(scene_record_path(path))
    if "error" in binding:
        raise ForceCurveError(binding["error"])
    return binding["key"]


def _verified_volume(binding, step, *, decode=True):
    """Keep raw previews and verified force data in separate cache entries."""
    if "error" in binding:
        raise ForceCurveError(binding["error"])
    if step < binding["first"]:
        return None
    try:
        vtm, volume, pair = binding["pairs"][step]
        block_key = _verified_file(vtm, pair["vtm"])
        if os.path.abspath(read_vtm(vtm)["Volume"]) != volume:
            raise ValueError("The VTM points to a different Volume.")
        volume_key = _verified_file(volume, pair["volume"])
        if not decode:
            return volume_key
        mesh = _VTU_CACHE.get(volume_key)
        if mesh is None:
            mesh = read_hdf(volume) if _is_hdf(volume) else read_vtu(volume)
            if (_file_key(volume) != volume_key[:-1] or _file_key(vtm) != block_key[:-1]):
                raise ValueError("Files changed during import.")
            _remember(volume_key, mesh)
        else:
            _VTU_CACHE.move_to_end(volume_key)
        return mesh
    except (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError,
            RuntimeError, ET.ParseError, VtuParseError) as exc:
        raise ForceCurveError(f"Cannot verify step {step}. {exc} "
                              "Restore the original result files or select another run.") from exc
