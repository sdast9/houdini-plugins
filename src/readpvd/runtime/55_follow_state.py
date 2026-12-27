# =============================================================================
# Follow Running Simulation (periodic auto-refresh while PolyFEM is writing)
# =============================================================================

_FOLLOW_WATCHERS = {}


def _stop_following(node_or_id):
    """Unregister any active Follow Running Simulation watcher for a node."""
    sid = node_or_id if isinstance(node_or_id, int) else node_or_id.sessionId()
    watcher = _FOLLOW_WATCHERS.pop(sid, None)
    if watcher is None:
        return
    callback = watcher.get("callback")
    if callback is not None and hou.isUIAvailable():
        try:
            hou.ui.removeEventLoopCallback(callback)
        except Exception:
            pass


def _manifest_is_finished(manifest):
    """True only once run-manifest.json records a finalized completion state.

    PolyFEM writes completion={"status": "running", "exit_status": null,
    "finished_at": null, ...} as soon as a run starts, so a non-empty
    completion dict alone does NOT mean the run has finished.
    """
    if not isinstance(manifest, dict):
        return False
    completion = manifest.get("completion")
    if not isinstance(completion, dict) or not completion:
        return False
    status = str(completion.get("status") or "").strip().lower()
    if status in ("running", "in_progress", "active"):
        return False
    if status:
        return True
    return (completion.get("finished_at") is not None
            or completion.get("exit_status") is not None)


def _follow_identity(path, manifest):
    if not manifest:
        return None
    for key in ("run_id", "started_at"):
        if manifest.get(key):
            return key, manifest[key]
    try:
        manifest_path = os.path.join(os.path.dirname(os.path.abspath(path)),
                                     "run-manifest.json")
        return "file", _file_key(manifest_path)[1:]
    except OSError:
        return None


def _follow_status(node, message):
    message = _set_availability_status(node, message)
    if hou.isUIAvailable():
        hou.ui.setStatusMessage(message, hou.severityType.Message)


_STEP_COUNT_DATA = "readpvd_step_count"


def _save_step_count(node, path, count):
    node.setUserData(_STEP_COUNT_DATA, json.dumps((os.path.abspath(path), count)))


def poll_running_simulation(node, force=False, jump_frame=None):
    """Check once whether a running simulation wrote new steps or finished."""
    sid = node.sessionId()
    pvd_path = node.evalParm("PVD_file").strip()
    if not node.evalParm("follow_running") or not pvd_path:
        _stop_following(sid)
        return {"action": "stopped", "steps": 0}
    watcher = _FOLLOW_WATCHERS.setdefault(sid, {
        "last_poll": 0.0, "path": pvd_path, "last_pvd_key": None,
        "last_count": 0, "baseline": None, "run_identity": None,
        "prior_run_pvd_key": None,
    })
    if watcher["path"] != pvd_path:
        watcher.update(path=pvd_path, last_pvd_key=None, last_count=0,
                       baseline=None, run_identity=None, prior_run_pvd_key=None)
    now = time.monotonic()
    interval = max(0.5, float(node.evalParm("follow_interval")))
    if not force and now - watcher["last_poll"] < interval:
        return {"action": "noop", "steps": watcher["last_count"]}
    watcher["last_poll"] = now

    manifest = run_manifest(pvd_path)
    identity = _follow_identity(pvd_path, manifest)
    baseline = watcher["baseline"]
    if baseline is not None and (identity is None or identity == baseline):
        _follow_status(node, "Waiting for new run (previous run completed)")
        return {"action": "noop", "steps": watcher["last_count"]}

    previous = watcher["run_identity"]
    if identity is not None:
        if identity != previous and (baseline is not None or previous is not None):
            watcher.update(prior_run_pvd_key=(watcher["last_pvd_key"]
                                              or watcher["prior_run_pvd_key"]),
                           last_pvd_key=None, last_count=0)
            _invalidate_pvd_caches(pvd_path)
            _bump_data_epoch(node)
            clear_cache({"node": node})
        watcher.update(baseline=None, run_identity=identity)
    finished = _manifest_is_finished(manifest)
    action = "noop"
    steps = watcher["last_count"]
    try:
        pvd_key = _file_key(pvd_path)
    except FileNotFoundError:
        pvd_key = None
        watcher.update(last_pvd_key=None, last_count=0)
        steps = 0

    prior = watcher["prior_run_pvd_key"]
    completion = (manifest or {}).get("completion") or {}
    status = str(completion.get("status") or "").strip().lower()
    failed = (status not in ("", "completed", "success", "succeeded")
              or completion.get("exit_status") not in (None, 0))
    if pvd_key is not None and pvd_key == prior and (not finished or failed):
        # This is still the previous run's collection.
        if not finished:
            _follow_status(node, "Waiting for the new run to write its PVD.")
            return {"action": "noop", "steps": 0}
        pvd_key = None
        steps = 0
    if pvd_key is not None and (pvd_key != watcher["last_pvd_key"] or finished):
        try:
            entries = read_pvd(pvd_path)
        except (OSError, ET.ParseError, VtuParseError, ValueError):
            # The solver may be replacing the collection. Retry next tick.
            return {"action": "noop", "steps": steps}
        previous_count = steps
        steps = len(entries)
        if steps < previous_count:
            _bump_data_epoch(node)
            clear_cache({"node": node})
            watcher.update(last_pvd_key=None, last_count=0)
        if entries:
            refresh({"node": node})
            do_jump = hou.isUIAvailable() if jump_frame is None else bool(jump_frame)
            if do_jump and (steps != previous_count or force):
                hou.setFrame(int(entry_frame(node, steps - 1)))
            action = "refreshed"
        watcher.update(last_pvd_key=pvd_key, last_count=steps, prior_run_pvd_key=None)

    if finished:
        node.parm("follow_running").set(0)
        _stop_following(sid)
        _follow_status(node, f"Run finished ({steps} steps) — stopped following.")
        action = "finished"
    return {"action": action, "steps": steps}


def toggle_follow_running(kwargs, restoring=False):
    """Arm Follow explicitly, or restore the saved setting after scene load."""
    node = kwargs["node"]
    sid = node.sessionId()
    _stop_following(sid)
    _cancel_ahead(node.sessionId())
    if not node.evalParm("follow_running"):
        return
    path = node.evalParm("PVD_file").strip()
    if not path:
        node.parm("follow_running").set(0)
        _follow_status(node, "Select a PVD file before enabling Follow Running Simulation.")
        return
    manifest = run_manifest(path)
    finished = _manifest_is_finished(manifest)
    if restoring and finished:
        node.parm("follow_running").set(0)
        return
    identity = _follow_identity(path, manifest)
    try:
        pvd_key = _file_key(path)
        count = len(read_pvd(path))
    except (OSError, ET.ParseError, VtuParseError, ValueError):
        pvd_key, count = None, 0
    saved_path, saved_count = json.loads(node.userData(_STEP_COUNT_DATA) or "[null, 0]")
    catch_up = restoring and count > (saved_count if saved_path == os.path.abspath(path) else 0)
    if not catch_up and count:
        _save_step_count(node, path, count)

    def tick(force=False):
        try:
            poll_running_simulation(node, force=force)
        except hou.ObjectWasDeleted:
            _stop_following(sid)
        except (OSError, ET.ParseError, VtuParseError) as error:
            _follow_status(node, f"Waiting for simulation output: {error}")
        except Exception as error:
            _stop_following(sid)
            node.parm("follow_running").set(0)
            _follow_status(node, f"Follow Running Simulation stopped: {error}")

    _FOLLOW_WATCHERS[sid] = {
        "last_poll": 0.0, "path": path, "last_pvd_key": None if catch_up else pvd_key,
        "last_count": saved_count if catch_up else count,
        "baseline": identity if finished else None, "prior_run_pvd_key": None,
        "run_identity": None if finished else identity,
        "callback": tick if hou.isUIAvailable() else None,
    }
    if hou.isUIAvailable():
        try:
            hou.ui.addEventLoopCallback(tick)
        except Exception as error:
            _stop_following(sid)
            node.parm("follow_running").set(0)
            _follow_status(node, f"Follow Running Simulation stopped: {error}")
            return
    tick(force=True)


def _frame_after_load(node):
    """Let the file parameter finish changing before cooking the display."""
    if not hou.isUIAvailable():
        return
    # Cooking from inside the PVD callback can build the entire topology
    # twice. A one-shot callback also lets rapid file changes supersede a
    # pending view reset. Never follow a replacement node at the same path.
    sid = node.sessionId()
    path = node.evalParm("PVD_file")

    def frame():
        try:
            current = hou.nodeBySessionId(sid)
            if current is not None and current.evalParm("PVD_file") == path:
                _frame_result(current)
        except hou.Error:
            pass  # Deleted or replaced while its file was loading.

    hou.ui.postEventCallback(frame)


def _frame_result(node):
    """Frame the Scene Viewer on the loaded result (interactive sessions)."""
    viewer = _scene_viewer()
    if viewer is None:
        return
    try:
        output = node.node("output")
        bbox = output.geometry().boundingBox()
        if not bbox.isValid():
            return
        try:
            bbox = bbox * node.worldTransform()
        except (TypeError, AttributeError, hou.Error):
            pass
        viewer.curViewport().frameBoundingBox(bbox)
    except (hou.Error, AttributeError):
        pass


_VIEW_FRAME_BYTES = {}


def _cache_views(node):
    return (node.evalParm("cache") and node.evalParm("cache_view")
            and not node.evalParm("follow_running"))


def _measure_view(sid, geo):
    size = int(geo.intrinsicValue("memoryusage"))
    _VIEW_FRAME_BYTES[sid] = max(_VIEW_FRAME_BYTES.get(sid, 0), size)


def _combined_frame_bytes(node):
    sid = node.sessionId()
    return (_CACHE_FRAME_BYTES.get(sid, 0)
            + (_VIEW_FRAME_BYTES.get(sid, 0) if _cache_views(node) else 0))


def toggle_view_cache(kwargs):
    node = kwargs["node"]
    view = node.node("view_cache")
    if view is not None:
        view.parm("clear").pressButton()
    _VIEW_FRAME_BYTES.pop(node.sessionId(), None)
    _VIEW_CONTENTS.pop(node.sessionId(), None)


def clear_cache(kwargs=None):
    """Flush the cooked-frame cache (cache1). Never moves the playbar.

    Pressing an internal button is allowed on a locked asset; nothing here
    may unlock the node (allowEditingOfContents), or the instance stops
    receiving later asset rebuilds.
    """
    node = hou.pwd() if kwargs is None else kwargs["node"]
    _cancel_ahead(node.sessionId())
    toggle_view_cache({"node": node})
    cache_node = node.node("cache1")
    if cache_node is not None:
        cache_node.parm("clear").pressButton()
    pvd_path = node.evalParm("PVD_file")
    if pvd_path:
        for key in list(_OVERLAY_SAMPLE_CACHE):
            if key[0] == os.path.abspath(pvd_path):
                del _OVERLAY_SAMPLE_CACHE[key]
    _COOKED_FRAMES.pop(node.sessionId(), None)
    _CACHE_CLEARED.add(node.sessionId())
    _CACHE_CONTENTS.pop(node.sessionId(), None)
    _CACHE_FRAME_BYTES.pop(node.sessionId(), None)
    # Cache Status reads this counter, so it updates the moment the button is
    # pressed instead of on the next frame change.
    epoch = node.parm("cache_epoch")
    if epoch is not None:
        epoch.set(epoch.eval() + 1)


def toggle_cache(kwargs):
    # cache_switch follows the toggle by expression; turning the cache off
    # also releases the frames it holds.
    clear_cache(kwargs)


def release_instance(sid):
    """Release only the deleted reader's state. File caches serve other readers."""
    _cancel_ahead(sid)
    _stop_following(sid)
    _CACHE_CLEARED.discard(sid)
    for cache in (_COOKED_FRAMES, _CACHE_CONTENTS, _VIEW_CONTENTS, _CACHE_FRAME_BYTES, _VIEW_FRAME_BYTES, _FORCE_CURVES,
                  _AUTOPLACED_LEGEND, _AUTOPLACED_GNOMON):
        cache.pop(sid, None)
    chart = _CHART_WINDOWS.pop(sid, None)
    if chart is not None:
        try:
            chart.close()
        except RuntimeError:
            pass  # Qt may have destroyed the native window already.


# Measured size of one cached frame per asset instance (bytes), updated
# whenever the cache's input is already cooked.
_CACHE_FRAME_BYTES = {}
CACHE_FRAME_CEILING = 2500   # the Cache SOP's own default Max Frames


def _physical_memory():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return 16 << 30


def _cache_budget_bytes(asset):
    parm = asset.parm("cache_memory_gb")
    limit_gb = parm.eval() if parm is not None else 0.0
    if math.isfinite(limit_gb) and limit_gb > 0:
        return int(min(limit_gb * (1 << 30), sys.maxsize))
    return _physical_memory() // 2


def _measure_cache_frame(sid, geo):
    # The next maxframes evaluation can precede that step's data cook.
    # A small rest frame must not raise the limit while larger frames are
    # still resident. Keep a high-water mark until the cache is cleared.
    if geo is None:
        return
    try:
        size = int(geo.intrinsicValue("memoryusage"))
    except (hou.Error, TypeError, ValueError):
        return
    if size > _CACHE_FRAME_BYTES.get(sid, 0):
        _CACHE_FRAME_BYTES[sid] = size


def cache_frame_limit(cache_node):
    """Max Frames for cache1: as many frames as fit the memory budget.

    Evaluated by cache1's maxframes expression on every cook. The frame size
    is read only from an input that is already cooked, so a cache hit never
    forces the upstream stages to run.
    """
    asset = cache_node.parent()
    key = asset.sessionId()
    source = cache_node.input(0)
    if source is not None and not source.needsToCook():
        try:
            if cache_node.name() == "view_cache":
                _measure_view(key, source.geometry())
            else:
                _measure_cache_frame(key, source.geometry())
        except hou.Error:
            pass
    size = _combined_frame_bytes(asset)
    if not size:
        return CACHE_FRAME_CEILING
    return int(max(1, min(CACHE_FRAME_CEILING,
                          _cache_budget_bytes(asset) // size)))


# Last frames/memory the Cache SOP reported, per asset instance, and the
# instances whose cache was cleared since their last new frame.
_CACHE_CONTENTS = {}
_VIEW_CONTENTS = {}
_CACHE_CLEARED = set()


def _cache_contents(node, cache_node, *, view=False, current_only=False):
    """(frames cached, memory text) as the Cache SOP reports them.

    Reading the info tree of a node that needs to cook would cook it (and,
    right after Clear Cache, re-cache the frame on screen), so a dirty cache
    can only report the last known contents. The status display requests
    current counts only. A finished-view hit can skip the raw SOP entirely.
    """
    key = node.sessionId()
    history = _VIEW_CONTENTS if view else _CACHE_CONTENTS
    fallback = None if current_only else history.get(key)
    if cache_node.needsToCook():
        if (key in _CACHE_CLEARED and not _COOKED_FRAMES.get(key)
                and not _CACHE_FRAME_BYTES.get(key) and not _VIEW_FRAME_BYTES.get(key)):
            return 0, "0 B"
        return fallback
    try:
        rows = dict(cache_node.infoTree(verbose=False).branches()[
            "Cache SOP Info"].rows())
        contents = (int(rows["Geometries Cached"].split("/")[0]),
                    rows["Memory Used"])
    except (hou.Error, KeyError, ValueError, AttributeError):
        return fallback
    history[key] = contents
    if contents[0]:
        _CACHE_CLEARED.discard(key)
    return contents


def _system_memory():
    """(total, available) physical memory in bytes, or None."""
    try:
        import psutil
        memory = psutil.virtual_memory()
        return int(memory.total), int(memory.available)
    except Exception:
        return None


def _houdini_memory_bytes():
    """Resident memory of this Houdini process in bytes, or None."""
    try:
        import psutil
        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        pass
    try:
        rss_kb = subprocess.run(
            ["ps", "-o", "rss=", "-p", str(os.getpid())],
            capture_output=True, text=True, timeout=2).stdout.strip()
        return int(rss_kb) * 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def available_memory_gb():
    """System memory available right now, in GB (the OnCreated default for
    Cache Memory Limit); falls back to half of physical memory."""
    memory = _system_memory()
    available = memory[1] if memory else _physical_memory() // 2
    return round(available / float(1 << 30), 1)


def cache_status_text(node):
    hou.frame()   # time-dependent, so the readout refreshes as frames load
    node.evalParm("cache_epoch")   # ... and when Clear Cache is pressed
    if not node.evalParm("cache"):
        return "Cache off: every frame change reads its result file."
    budget = _cache_budget_bytes(node)
    size = _combined_frame_bytes(node)
    cache_node = node.node("cache1")
    raw = (_cache_contents(node, cache_node, current_only=True)
           if cache_node is not None else None)
    # Lead with the cache that can serve a repeat, even in a narrow pane.
    finished = _cache_views(node)
    current = raw
    if finished:
        view = node.node("view_cache")
        current = (_cache_contents(node, view, view=True, current_only=True)
                   if view is not None else None)
    held = "View count pending" if finished else "Frame count pending"
    used = ""
    if current is not None:
        count, memory = current
        suffix = "s" if count != 1 else ""
        if count == 0 and node.sessionId() in _CACHE_CLEARED:
            held = "Cleared: 0 frames cached"
        elif finished:
            held = f"{count} finished view{suffix}"
        else:
            held = f"{count} frame{suffix} cached"
        used = f" | {memory} used"
    if finished:
        if raw is None:
            used += " | Raw count unavailable"
        else:
            count, memory = raw
            used += f" | {count} raw frame{'s' if count != 1 else ''} {memory}"
    if not size:
        return f"{held} | {budget / (1 << 30):.1f} GB limit. Load a step to estimate capacity."
    if size > budget:
        return f"One frame exceeds the limit. Houdini keeps at least one.{used}"
    frames = min(CACHE_FRAME_CEILING, budget // size)
    measured = (f"{size / (1 << 20):.1f} MB" if size >= 1 << 20
                else f"{size / 1024:.1f} KB")
    capacity = f"~{frames} fit" if frames != 1 else "~1 fits"
    label = "Raw + view" if finished else "Largest frame"
    return f"{held} / {capacity}{used} | {label} {measured}"


def memory_status_text(node):
    hou.frame()   # time-dependent, so the readout refreshes as frames load
    gb = float(1 << 30)
    parts = []
    houdini = _houdini_memory_bytes()
    if houdini:
        parts.append(f"Houdini {houdini / gb:.1f} GB")
    memory = _system_memory()
    if memory:
        total, available = memory
        parts.append(f"{available / gb:.1f} GB available of {total / gb:.1f} GB")
    return " | ".join(parts) or "Memory use is not available on this system."


