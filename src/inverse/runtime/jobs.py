"""Local snapshots, background lifecycle and explicit result verification."""
import webbrowser
import zipfile
import textwrap
from functools import lru_cache

_IB_UI_ERRORS = (hou.Error, ValueError, TypeError, OSError, KeyError, IndexError, OverflowError, csv.Error,
                 EOFError, zipfile.BadZipFile,
                 MshParseError, subprocess.SubprocessError, np.linalg.LinAlgError)
_IB_WATCH = {}
_IB_PROCESSES = {}


def ib_wrap(text):
    return "\n".join(textwrap.fill(line, width=42, break_long_words=False, break_on_hyphens=False)
                     for line in text.splitlines())


def ib_error(node, exc):
    text = str(exc).strip() or exc.__class__.__name__
    node.parm("setup_report").set("Check needed\n"+text)
    if hou.isUIAvailable():
        hou.ui.displayMessage(text, severity=hou.severityType.Error, title="PolyFEM Inverse Biomechanics")
    else:
        print("Inverse biomechanics · "+text, file=sys.stderr)
    return None


def ib_next_path(node, kind):
    raw = node.evalParm("working_dir").strip()
    ib_require(raw, "Specify a working directory.")
    parent = Path(raw).expanduser().resolve()
    ib_require(not parent.is_file(), "Working Directory points to a file.")
    for i in itertools.count(1):
        candidate = parent/f"{kind}_{i:04}"
        if not os.path.lexists(candidate):
            return candidate


def ib_run_folder(node):
    raw = node.evalParm("run_path").strip()
    ib_require(raw, "No saved run. Run the study first.")
    root = Path(raw).expanduser().resolve()
    ib_require((root/"manifest.json").is_file() and (root/"input"/"study.json").is_file(),
               "Choose a saved inverse run folder on Results.")
    return root


def ib_read_status(folder):
    def read():
        return json.loads((folder/"status.json").read_text(encoding="utf-8"))
    state = read()
    proc = _IB_PROCESSES.get(str(folder))
    failed = None
    if proc is not None and proc.poll() is not None:
        _IB_PROCESSES.pop(str(folder), None)
        failed = f"Worker exited {proc.returncode}."
    elif proc is None and state["state"] in ("starting", "running") and os.name == "posix":
        # After a session is reopened the original Popen handle no longer exists.
        pid = state.get("pid", 0)
        if isinstance(pid, int) and 0 < pid < 2**31:
            try:
                os.kill(pid, 0)  # POSIX liveness test, no signal sent.
            except ProcessLookupError:
                failed = "The saved worker has exited."
            except PermissionError:
                pass
        elif state["state"] == "starting" and time.time()-state["updated"] > 180:
            failed = "The worker did not start."
    if failed:
        # An atomic completion may have landed after the initial read and before poll.
        state = read()
        if state["state"] in ("starting", "running"):
            state.update(state="failed", message=failed+" See worker.log.")
    return state


def ib_running(node):
    try:
        root = ib_run_folder(node)
        return ib_read_status(root)["state"] in ("running", "starting")
    except _IB_UI_ERRORS:
        return False


def ib_refresh(kwargs):
    node = kwargs["node"]
    try:
        root = ib_run_folder(node)
        state = ib_read_status(root)
        text = state["message"]
        if state.get("objective") is not None:
            text += f"\nBest objective  {state['objective']:.5g}   ·   {state['elapsed']:.1f} s"
            text += "\n"+"   ".join(f"{k}  {v:.6g}" for k, v in state.get("values", {}).items())
        text = ib_wrap(text)
        if node.evalParm("run_status") != text:
            with hou.undos.disabler():
                node.parm("run_status").set(text)
        return state
    except _IB_UI_ERRORS as exc:
        node.parm("run_status").set(str(exc))
        return {}


def ib_watch(node):
    if not hou.isUIAvailable() or node.sessionId() in _IB_WATCH:
        return
    key = node.sessionId()
    previous = [0.]
    def poll():
        if time.monotonic()-previous[0] < .75:
            return
        previous[0] = time.monotonic()
        obj = hou.nodeBySessionId(key)
        if obj is not None and ib_refresh({"node":obj}).get("state") in ("running", "starting"):
            return
        _IB_WATCH.pop(key, None)
        hou.ui.removeEventLoopCallback(poll)
    _IB_WATCH[key] = poll
    hou.ui.addEventLoopCallback(poll)


def ib_check(kwargs):
    node = kwargs["node"]
    try:
        loader = IBCapture(node)
        spec, arrays = loader.collect()
        study = IBStudy(spec, arrays)
        lines = [study.summary()]
        ids = np.unique(study.mesh.groups)
        if np.any(ids != -1):
            lines.append("Surface tags   "+", ".join(str(x) for x in ids if x != -1))
        lines.append("Body IDs   "+", ".join(map(str, np.unique(study.mesh.body)[:30])))
        groups = [key[6:] for key in arrays if key.startswith(("cells_", "nodes_"))]
        if groups:
            lines.append("Groups   "+", ".join(sorted(set(groups))[:35]))
        if not ib_binary(node, required=False):
            lines.append("Choose PolyFEM_bin before running.")
        node.parm("setup_report").set(ib_wrap("\n".join(lines)))
        node.parm("view_results").set(0)
        node.node("SETUP").cook(force=True)
        return study
    except _IB_UI_ERRORS as exc:
        return ib_error(node, exc)


def ib_binary(node, required=True):
    raw = (node.evalParm("polyfem_bin").strip() or os.environ.get("POLYFEM_BIN", "").strip() or
           os.environ.get("POLYFEM_MECHANICS_BIN", "").strip() or "PolyFEM_bin")
    resolved = shutil.which(os.path.expanduser(raw)) if raw else None
    if not resolved:
        if required:
            raise IBInputError("Choose PolyFEM_bin on Main or set POLYFEM_BIN.")
        return None
    return str(Path(resolved).resolve())


def ib_runner_python(node):
    raw = node.evalParm("worker_python").strip()
    if raw:
        path = shutil.which(os.path.expanduser(raw))
    else:
        name = "hython.exe" if os.name == "nt" else "hython"
        path = Path(hou.getenv("HFS"))/"bin"/name
    ib_require(path and Path(path).is_file(), "Choose a Python interpreter with NumPy, or leave Worker Python blank.")
    return str(path)


def ib_sections(node):
    parts = node.type().definition().sections()
    # The common VTU reader has a standalone command line. Load that code as a module.
    result = ["_ib_entry = __name__\n__name__ = 'polyfem_inverse_engine'"]
    for name in sorted(k for k in parts if re.match(r"^py_\d+_.+\.py$", k)):
        result.append(parts[name].contents())
        if name.endswith("_worker.py"):
            break
    ib_require(result and "def ib_worker(" in result[-1], "The worker is missing from this definition.")
    result.append('__name__ = _ib_entry\nif __name__ == "__main__":\n    sys.exit(ib_worker(Path(__file__).resolve().parents[1], sys.argv[1]))')
    return "\n".join(result)+"\n", parts["Report.html"].contents()


def ib_verify_inputs(node, root):
    record, study = ib_restore(root)
    spec, arrays = IBCapture(node).collect()
    ib_require(ib_digest(spec, arrays) == record["digest"],
               "Current measurements, geometry or study settings differ from this run. Restore the original "
               "inputs or run the revised study. The saved report remains available on disk.")
    return record, study


def ib_prepare(node, run, restart=False):
    ib_require(not ib_running(node), "A job is already active. Stop it or wait for completion.")
    loader = IBCapture(node)
    spec, arrays = loader.collect()
    binary = ib_binary(node)
    warm = None
    if restart:
        old = ib_run_folder(node)
        record, previous = ib_restore(old)
        # A warm start is a new run. More time or search steps may be necessary
        # after interruption. Preserve the exact inverse problem and load path.
        comparison = dict(spec, settings=spec["settings"].copy())
        original = previous.spec["settings"]
        for key in ("limit", "iterations", "timeout"):
            if key in original:
                comparison["settings"][key] = original[key]
            else:
                comparison["settings"].pop(key, None)
        ib_require(ib_digest(comparison, arrays) == record["digest"],
                   "Study inputs differ. Only the solve budget, iterations per start and "
                   "seconds per solve may change for Restart from Best.")
        ib_require(ib_file_sha(binary) == record["solver"], "Use the original solver for a restart.")
        ib_require((old/"checkpoint.json").is_file(), "No successful parameter trial to restart from.")
        checkpoint = json.loads((old/"checkpoint.json").read_text(encoding="utf-8"))
        if "snapshot_id" in record or "checksum" in checkpoint:
            signature = checkpoint.pop("checksum", None)
            ib_require(hashlib.sha256(ib_json(checkpoint).encode()).hexdigest() == signature and
                       checkpoint["manifest_digest"] == ib_file_sha(old/"manifest.json"),
                       "The best-parameter checkpoint changed or belongs to another run.")
        warm = checkpoint["values"]
        ib_require(spec["settings"]["mode"] == "fit", "Restart is available for fitted studies.")
    if run:
        python = ib_runner_python(node)
    root = ib_next_path(node, "inverse")
    engine, template = ib_sections(node)
    study = ib_snapshot(root, spec, arrays, binary, engine, template, loader.sources, warm)
    node.parm("setup_report").set(ib_wrap(study.summary()))
    node.parm("view_results").set(0)
    # Anchor new project-local results to the scene, keeping explicit external paths unchanged.
    hip = Path(hou.getenv("HIP") or ".").resolve()
    if not hou.hipFile.isNewFile() and root.is_relative_to(hip):
        node.parm("run_path").set("$HIP/"+root.relative_to(hip).as_posix())
    else:
        node.parm("run_path").set(str(root))
    node.parm("result_report").set("Results will appear after a verified replay.")
    if not run:
        for i, case in enumerate(study.cases, 1):
            ib_inputs(study, case, study.parameters.initial, root/"starting"/f"case_{i:03}")
        ib_refresh({"node":node})
        return str(root)
    args = [python, str(root/"input"/"engine.py"), binary]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", HOUDINI_MAXTHREADS="1", PYTHONDONTWRITEBYTECODE="1")
    startup = dict(state="starting", message="Starting local worker…", updated=time.time())
    ib_save(root/"status.json", startup)
    try:
        with (root/"worker.log").open("x", encoding="utf-8") as stream:
            proc = subprocess.Popen(args, cwd=root, env=env, stdin=subprocess.DEVNULL,
                                    stdout=stream, stderr=subprocess.STDOUT, start_new_session=os.name!="nt",
                                    creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP if os.name=="nt" else 0))
        _IB_PROCESSES[str(root)] = proc
    except OSError as exc:
        ib_save(root/"status.json", dict(state="failed", message=str(exc)))
        raise
    ib_refresh({"node":node})
    ib_watch(node)
    return str(root)


def ib_write(kwargs):
    node = kwargs["node"]
    try:
        return ib_prepare(node, False)
    except _IB_UI_ERRORS as exc:
        return ib_error(node, exc)


def ib_launch(kwargs):
    node = kwargs["node"]
    try:
        return ib_prepare(node, True)
    except _IB_UI_ERRORS as exc:
        return ib_error(node, exc)


def ib_restart(kwargs):
    node = kwargs["node"]
    try:
        return ib_prepare(node, True, True)
    except _IB_UI_ERRORS as exc:
        return ib_error(node, exc)


def ib_stop(kwargs):
    node = kwargs["node"]
    try:
        root = ib_run_folder(node)
        if ib_running(node):
            with (root/"CANCEL").open("x") as f:
                f.write("User requested cancellation\n")
            node.parm("run_status").set("Stopping the active solve…")
    except FileExistsError:
        return
    except _IB_UI_ERRORS as exc:
        return ib_error(node, exc)


def ib_finished(node, check=True):
    folder = ib_run_folder(node)
    status = ib_read_status(folder)
    ib_require(status.get("state") == "complete", status["message"])
    if check:
        record, _ = ib_verify_inputs(node, folder)
    else:
        record = json.loads((folder/"manifest.json").read_text(encoding="utf-8"))
    result = folder/"results.json"
    ib_require(ib_file_sha(result) == status["result_digest"], "Saved results changed. Check the run folder.")
    data = json.loads(result.read_text(encoding="utf-8"))
    ib_require(data["study_digest"] == record["digest"], "These results belong to another study.")
    if "snapshot_id" in record or data.get("manifest_digest"):
        ib_require(data.get("manifest_digest") == ib_file_sha(folder/"manifest.json"),
                   "These results belong to a different run or the manifest changed.")
    return folder, data, status


def ib_case_result(node, folder, data):
    number = node.evalParm("view_case")
    ib_require(1 <= number <= len(data["cases"]), f"Choose an experiment from 1 to {len(data['cases'])}.")
    result = data["cases"][number-1]
    ib_require(result["folder"] == f"best/case_{number:03}", "Unexpected saved case path.")
    return result, folder/result["folder"]


def ib_open(kwargs):
    node = kwargs["node"]
    try:
        root, data, status = ib_finished(node)
        info, path = ib_case_result(node, root, data)
        node.node("PREDICTION").cook(force=True)
        sop = node.node("PREDICTION")
        ib_require(not sop.errors(), " ".join(sop.errors()))
        node.parm("view_results").set(1)
        node.node("VIEWPORT").cook(force=True)
        ib_require(not node.node("VIEWPORT").errors(), " ".join(node.node("VIEWPORT").errors()))
        node.setDisplayFlag(True)
        lines = [f"{v['name']} = {v['value']:.6g} {v['unit']}" for v in data["parameters"]]
        dg = data["diagnosis"]
        if "rank" in dg:
            lines.append(f"Local data rank   {dg['rank']} / {len(data['parameters'])}")
        if data.get("synthetic_source"):
            lines.insert(0, "Synthetic teaching data")
        if data.get("angle_check", None) and "groups" in data["angle_check"]:
            item = data["angle_check"]
            lines.append(f"Compare {item['angle']:.4g}° and {item['alternative']:.4g}° in View Report.")
        if data["check_rms"] is not None:
            lines.append(f"Held-out RMS   {data['check_rms']:.4g} σ")
        lines.extend(data["warnings"])
        node.parm("result_report").set(ib_wrap("\n".join(lines)) or "Prediction verified.")
        ib_view_info(kwargs)
        ib_refresh(kwargs)
        return str(path)
    except _IB_UI_ERRORS as exc:
        node.parm("view_results").set(0)
        return ib_error(node, exc)


def ib_report_button(kwargs):
    node = kwargs["node"]
    try:
        root, data, status = ib_finished(node, check=False)
        for name, digest in data.get("exports", {}).items():
            ib_require(Path(name).name == name and name.endswith(".csv") and
                       ib_file_sha(root/name) == digest, f"Report data changed after completion. Check {name}.")
        report = root/"report.html"
        ib_require(ib_file_sha(report) == status["report_digest"], "The report changed after completion.")
        if hou.isUIAvailable():
            webbrowser.open(report.as_uri())
        return str(report)
    except _IB_UI_ERRORS as exc:
        return ib_error(node, exc)


def ib_files_button(kwargs):
    node = kwargs["node"]
    try:
        root = ib_run_folder(node)
        if hou.isUIAvailable():
            hou.ui.showInFileBrowser(str(root/"status.json"))
        return str(root)
    except _IB_UI_ERRORS as exc:
        return ib_error(node, exc)


def ib_apply(kwargs):
    node = kwargs["node"]
    try:
        root, data, status = ib_finished(node)
        ib_require(data["mode"] == "fit", "Apply values is available after a fit.")
        targets = {p.strip() for row in data["parameters"] for p in row["targets"].split(",")}
        changes = {}
        for i in range(1, node.evalParm("materials")+1):
            if not node.evalParm(f"material_use{i}"):
                continue
            name = node.evalParm(f"material_name{i}").strip()
            for key in _IB_LAWS[node.evalParm(f"material_law{i}")][1]:
                target = name+"."+key
                if target in targets:
                    changes[f"material_{key}{i}"] = data["values"][target]
        units = IBUnits(json.loads((root/"input/study.json").read_text(encoding="utf-8"))["units"])
        for i in range(1, node.evalParm("experiments")+1):
            if not node.evalParm(f"case_use{i}") or node.evalParm(f"case_source{i}") != "single":
                continue
            name = node.evalParm(f"case_name{i}").strip()+".load"
            if name in targets:
                kind = node.evalParm(f"case_kind{i}")
                if kind in ("tracked","nodal"):
                    changes[f"case_multiplier{i}"] = data["values"][name]
                else:
                    factor = units.factor(_IB_OBS_KIND[kind], node.evalParm(f"case_unit{i}"))
                    changes[f"case_value{i}"] = data["values"][name]/factor
        ib_require(len(changes) == len(targets), "A fitted load belongs to an external series. "
                   "Use parameters.csv to update a copy of the series. No values were applied.")
        ib_require(all(not node.parm(k).isLocked() and not node.parm(k).keyframes() for k in changes),
                   "Target parameters must be editable constants. No values were applied.")
        with hou.undos.group("Apply inverse biomechanics fit"):
            node.setParms(changes)
            node.parm("view_results").set(0)
            node.parm("setup_report").set("Applied fitted values. Check Setup before starting a new study.")
        return changes
    except _IB_UI_ERRORS as exc:
        return ib_error(node, exc)


def ib_reader(kwargs):
    node = kwargs["node"]
    try:
        root, data, status = ib_finished(node)
        state, path = ib_case_result(node, root, data)
        pvd = path/"output"/"solution.pvd"
        ib_require(ib_file_sha(pvd.with_suffix(".vtu")) == state["vtu_digest"] and
                   ib_file_sha(pvd) == state["pvd_digest"], "The PVD collection or its solution has changed.")
        ib_require(hou.nodeType(hou.objNodeTypeCategory(), "readPVD::1.0"), "Install Read PVD 1.0 to use this viewer.")
        reader = node.parent().createNode("readPVD::1.0", node.name()+"_results")
        reader.setPosition(node.position()+hou.Vector2(0., -1.5))
        reader.setParms({"PVD_file":str(pvd), "show_deformed":1, "color_attrib":"solution", "color_reduction":"auto"})
        reader.hdaModule().start({"node":reader})
        reader.hdaModule().auto_range_default(reader)
        reader.setDisplayFlag(True)
        node.setDisplayFlag(False)
        return reader
    except _IB_UI_ERRORS as exc:
        return ib_error(node, exc)
