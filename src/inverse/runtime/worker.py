"""Recreate a study from an immutable snapshot. No Houdini imports below the engine boundary."""
def ib_snapshot(folder, spec, arrays, binary, engine, template, extras=None, warm=None):
    folder = Path(folder)
    study = IBStudy(spec, arrays)
    binary = Path(binary).expanduser().resolve()
    ib_require(binary.is_file() and os.access(binary, os.X_OK), "Select the PolyFEM_bin executable.")
    meta = subprocess.run([str(binary), "--build_info"], capture_output=True, check=True, timeout=15)
    build = json.loads(meta.stdout)
    ib_require("build" in build and "polyfem" in build.get("sources", {}),
               "Choose a PolyFEM build with provenance and nodal force support.")
    folder.mkdir(parents=True, exist_ok=False, mode=0o700)
    inp = folder/"input"
    inp.mkdir()
    ib_save(inp/"study.json", spec)
    np.savez_compressed(inp/"mesh.npz", **arrays)
    ib_save(inp/"build.json", build)
    ib_atomic(inp/"engine.py", engine)
    ib_atomic(inp/"template.html", template)
    files = {p.name: ib_file_sha(p) for p in inp.iterdir() if p.is_file()}
    ib_save(folder/"manifest.json", dict(schema=1, snapshot_id=os.urandom(16).hex(),
                                         digest=ib_digest(spec, arrays), files=files, binary=str(binary),
                                         solver=ib_file_sha(binary), sources=extras or [], warm=warm))
    ib_atomic(folder/"setup.txt", study.summary()+"\n")
    ib_save(folder/"status.json", dict(state="prepared", message="Checked and written. Ready to run.", updated=time.time()))
    return study


_IB_INPUTS = ("study.json", "mesh.npz", "build.json", "engine.py", "template.html")


def ib_check_files(folder, record):
    for name in _IB_INPUTS:
        ib_require(ib_file_sha(folder/"input"/name) == record["files"][name],
                   f"Changed run input {name}. Create a new run.")


def ib_restore(folder, verify=True):
    inp = folder/"input"
    record = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    if verify:
        ib_check_files(folder, record)
    spec = json.loads((inp/"study.json").read_text(encoding="utf-8"))
    with np.load(inp/"mesh.npz", allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    ib_require(ib_digest(spec, arrays) == record["digest"], "Study or mesh digest changed.")
    return record, IBStudy(spec, arrays)


def ib_worker(folder, binary):
    folder = Path(folder).resolve()
    status = folder/"status.json"
    search = None
    try:
        info = json.loads(status.read_text(encoding="utf-8"))
        ib_require(info["state"] in ("prepared", "starting"), "This study has already been run.")
        # Only the first worker may touch status, trials, checkpoints and results.
        with (folder/"worker.started").open("x", encoding="ascii") as f:
            f.write(str(os.getpid()))
    except (ValueError, KeyError, OSError, TypeError) as exc:
        print(f"Cannot start this snapshot. {exc}", file=sys.stderr)
        return 1
    try:
        ib_save(status, dict(state="running", message="Verifying inputs and solver", pid=os.getpid(), updated=time.time()))
        manifest = ib_file_sha(folder/"manifest.json")
        record, study = ib_restore(folder)
        template = (folder/"input"/"template.html").read_bytes()
        ib_require(hashlib.sha256(template).hexdigest() == record["files"]["template.html"],
                   "Changed report template. Create a new run.")
        ib_require(ib_file_sha(binary) == record["solver"], "The chosen PolyFEM executable changed.")
        if record.get("warm") is not None:
            warm = record["warm"]
            par = study.parameters
            for i, key in enumerate(par.names):
                lo, hi = par.bounds[i]
                ib_require(lo <= ib_number(warm[key], key) <= hi, "Out-of-bounds restart value.")
            par.start = par.encode(warm)
        search = IBSearch(study, binary, folder)
        reason = search.optimize()
        diagnostics = search.diagnose()
        profile = search.profile()
        noise = search.noise_refits()
        search.guard()
        ib_check_files(folder, record)
        data = ib_final(search, reason, diagnostics, profile, template.decode("utf-8"), noise=noise, pending=True)
        search.guard()
        ib_require(ib_file_sha(binary) == record["solver"], "Solver changed during fitting. Recheck the run.")
        ib_require(ib_file_sha(folder/"manifest.json") == manifest == search.manifest_digest,
                   "Run manifest changed while solving. Create a new run.")
        ib_check_files(folder, record)
        result_hash = ib_file_sha(folder/"results.pending")
        report_hash = ib_file_sha(folder/"report.pending")
        search.guard()
        os.replace(folder/"results.pending", folder/"results.json")
        os.replace(folder/"report.pending", folder/"report.html")
        warning = "   Review warnings." if data["warnings"] else ""
        search.progress(f"Complete   •   {reason}   •   {search.calls} solves."+warning, "complete",
                        result_digest=result_hash, report_digest=report_hash)
        return 0
    except Exception as exc:
        state = "cancelled" if isinstance(exc, IBStopped) else "failed"
        if search is not None:
            search.progress(str(exc), state)
        else:
            ib_save(status, dict(state=state, message=str(exc), updated=time.time()))
        traceback.print_exc()
        return 2 if state == "cancelled" else 1
