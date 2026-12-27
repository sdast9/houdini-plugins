# =============================================================================
# UI callbacks (playbar / cache / scaling), ported from 0.26
# =============================================================================


# Houdini frame -> _frame_signature of the data cook_frame read for it, per
# asset instance: the frames the cooked-frame cache (cache1) may hold.
_COOKED_FRAMES = {}


def sequence_report(node):
    """Read only the selected block, one step at a time, outside the mesh LRU."""
    path = node.evalParm("PVD_file")
    block = _source_block_token(node)
    if not path or not block:
        raise VtuParseError("Choose a PVD File and Source Block first.")
    entries = read_pvd(path)
    if not entries:
        raise VtuParseError("The PVD collection has no steps yet.")
    report = dict(block=block, total=len(entries), readable=0, missing=0, invalid=0,
                  first=None, last=None, changes=0, first_change=None, examples=[])
    previous = None
    with _progress(f"Checking {block} files") as progress:
        for step, (time_value, _) in enumerate(entries):
            progress.updateLongProgress(step / len(entries), f"Step {step} of {len(entries)-1}")
            target = None
            try:
                target = _frame_block_paths(path, step).get(block)
                if not target:
                    raise FileNotFoundError(f"{block} is not listed in this step")
                if not os.path.isfile(target):
                    raise FileNotFoundError(f"Missing file {target}")
                # Decode afresh without evicting interactive data or retaining
                # two large time steps while the next file is read.
                mesh = read_hdf(target) if _is_hdf(target) else read_vtu(target)
                _check_display_points(mesh)
                key = mesh["topo_key"]
                del mesh
            except (OSError, ET.ParseError, VtuParseError, ValueError) as error:
                report["missing" if isinstance(error, FileNotFoundError) else "invalid"] += 1
                if len(report["examples"]) < 6:
                    detail = str(error)
                    if target and target not in detail:
                        detail = f"{target} — {detail}"
                    report["examples"].append(f"Step {step} (t={time_value:g}) — {detail}")
                continue
            if previous is not None and previous != key:
                report["changes"] += 1
                if report["first_change"] is None:
                    report["first_change"] = step
            previous = key
            report["readable"] += 1
            if report["first"] is None:
                report["first"] = step
            report["last"] = step
    return report


def check_sequence(kwargs):
    node = kwargs["node"]
    try:
        report = sequence_report(node)
    except hou.OperationInterrupted:
        return None
    except (OSError, ET.ParseError, VtuParseError, ValueError) as error:
        _message(f"Could not check the sequence. {error}")
        return None
    lines = [f"{report['block']}   {report['readable']:,} of {report['total']:,} steps readable",
             f"{report['missing']:,} missing  •  {report['invalid']:,} unreadable"]
    if report["first"] is not None:
        lines.append(f"First readable step {report['first']}  •  Last {report['last']}")
    if report["changes"]:
        unit = "time" if report["changes"] == 1 else "times"
        lines.append(f"Mesh topology changed {report['changes']:,} {unit}, "
                     f"first at step {report['first_change']}.")
        if not node.evalParm("remesh_mode"):
            lines.append("Enable Remeshing Mode to follow the changing mesh.")
    details = [node.evalParm("PVD_file")]
    if report["examples"]:
        details.extend(["", *report["examples"]])
        more = report["missing"] + report["invalid"] - len(report["examples"])
        if more:
            details.append(f"… and {more:,} more affected steps.")
        lines.append("See Details for affected steps and files.")
        lines.append("If the run is still writing, refresh and check again.")
    summary = "\n".join(lines)
    text = summary + "\n\n" + "\n".join(details)
    if hou.isUIAvailable():
        choice = hou.ui.displayMessage(summary, title="Check Sequence", details="\n".join(details),
                                       buttons=("Close", "Copy Report"),
                                       default_choice=0, close_choice=0)
        if choice == 1:
            hou.ui.copyTextToClipboard(text)
    else:
        _message(text)
    return report


def _frame_signature(pvd_path, step):
    """(step shown, identity of every file it is read from) of one step.

    The step is clamped the way load_frame clamps it, so a frame past the
    end of a running simulation records the step it really showed."""
    try:
        entries = read_pvd(pvd_path)
    except Exception:
        return None
    if not entries:
        return None
    step = max(0, min(int(step), len(entries) - 1))
    paths = [entries[step][1]]
    try:
        paths.extend(_frame_block_paths(pvd_path, step).values())
    except Exception:
        pass
    keys = []
    for path in paths:
        try:
            keys.append(_file_key(path))
        except OSError:
            keys.append(None)
    return step, tuple(keys)


def stale_cooked_frames(node):
    """Houdini frames whose cooked data no longer matches the files on disk:
    their step's files were rewritten, or the frame now shows another step
    (the run reached it, or the scene record changed)."""
    path = node.evalParm("PVD_file")
    cooked = _COOKED_FRAMES.get(node.sessionId(), {})
    if not cooked:
        return []
    # Build the timeline once per refresh. Rebuilding a list of all
    # timestamps inside entry_index for every visited frame is quadratic.
    try:
        mapping = time_mapping(node)
        times = _pvd_times(node) if mapping is not None else ()
    except Exception:
        return sorted(cooked)
    stale = []
    for frame, signature in sorted(cooked.items()):
        try:
            step = (int(frame) if mapping is None else
                    _step_for_frame(times, mapping, frame))
        except (ValueError, OverflowError, hou.Error):
            step = None
        if step is None or _comparison_frame_key(node, path, step) != signature:
            stale.append(frame)
    return stale


def _bump_data_epoch(node):
    """Make the topology and frame stages read their files again."""
    epoch = node.parm("data_epoch")
    if epoch is not None:
        epoch.set(epoch.eval() + 1)


def refresh(kwargs=None, force_clear_cache=False):
    """Pick up new timesteps of the SAME simulation.

    Parsed files are keyed on path, file identity, size and timestamps. Aggregate caches are
    invalidated because referenced meshes can change without the PVD changing.
    The current frame stays in place. The cooked-frame cache is kept as long as every frame
    it may hold still shows the same step from the same files; a frame made
    from rewritten files (a rerun into the same folder) or from a step the
    run had not reached yet empties it, since the Cache SOP cannot drop
    single frames. Only a PVD file change (start) resets everything.
    """
    node = hou.pwd() if kwargs is None else kwargs["node"]
    pvd_path = node.evalParm("PVD_file")
    _cancel_ahead(node.sessionId())
    _invalidate_pvd_aggregates(pvd_path)
    try:
        entries = read_pvd(pvd_path)
    except Exception as e:
        # Likely the sim rewriting the .pvd mid-refresh: keep the current
        # playbar, caches, and settings; the next refresh will see it whole.
        _message(f"Failed to read .pvd: {e}")
        return
    if not entries:
        _message("Empty .pvd collection")
        return
    _save_step_count(node, pvd_path, len(entries))
    stale = stale_cooked_frames(node)
    # Failed cooks never enter _COOKED_FRAMES. A file can appear between
    # refreshes without the PVD changing, leaving the same stage in error.
    if not stale and any(stage is not None and stage.errors() for stage in
                         (node.node("topo_build"), node.node("frame_data"))):
        force_clear_cache = True
        _bump_data_epoch(node)
    if stale:
        force_clear_cache = True
        _bump_data_epoch(node)
        if hou.isUIAvailable():
            hou.ui.setStatusMessage(
                f"Read PVD: {len(stale)} cached frame(s) no longer match the "
                "result files (rerun or new steps); the cache was cleared.",
                hou.severityType.Message)
    if hou.isUIAvailable() and (
            node.parm("update_playbar") is None
            or node.evalParm("update_playbar")):
        first, last = playbar_range(node)
        hou.playbar.setUseIntegerFrames(True)
        hou.playbar.setFrameIncrement(1)
        hou.playbar.setFrameRange(first, last)
        hou.playbar.setPlaybackRange(first, last)
    sync_available_options({"node": node})
    if force_clear_cache:
        clear_cache(kwargs)
    elif _cache_views(node):
        # External reference and display-only files can change independently.
        toggle_view_cache({"node": node})


def _cache_path(key):
    while isinstance(key, tuple) and key:
        key = key[0]
    return os.path.abspath(key) if isinstance(key, str) else None


def _invalidate_pvd_aggregates(pvd_path):
    if not pvd_path:
        return
    path = os.path.abspath(pvd_path)
    for cache in (_SEQUENCE_METADATA_CACHE, _FORCE_FRAME_CACHE, _REFERENCE_CACHE,
                  _OVERLAY_SAMPLE_CACHE):
        for key in list(cache):
            if _cache_path(key) == path:
                del cache[key]
    companion_path = _fiber_companion_path(path)
    for key in list(_FIBER_POINT_CACHE):
        if key[0] == companion_path:
            del _FIBER_POINT_CACHE[key]
    for sid, memo in list(_FORCE_CURVES.items()):
        if _cache_path(memo["key"]) == path:
            del _FORCE_CURVES[sid]
    record = scene_record_path(path)
    for key in list(_FORCE_NODES_CACHE):
        if _cache_path(key) in (record, path):
            del _FORCE_NODES_CACHE[key]
    for cache in (_SCAN_CACHE, _EXTREMA_CACHE):
        if _cache_path(cache.get("key")) == path:
            cache.clear()


def _invalidate_pvd_caches(pvd_path):
    """Drop cached disk data belonging to this PVD's folder without evicting
    other Read PVD nodes in the same Houdini session."""
    if not pvd_path:
        return
    folder = os.path.dirname(os.path.abspath(pvd_path))
    prefix = folder + os.sep
    _invalidate_pvd_aggregates(pvd_path)
    for cache in (_PVD_CACHE, _VTM_CACHE, _FIELD_INFO_CACHE, _VTU_CACHE,
                  _FIBER_COMPANION_CACHE, _FIBER_POINT_CACHE, _MANIFEST_CACHE,
                  _BINDINGS, _VERIFIED_DIGESTS):
        for key in list(cache):
            if (_cache_path(key) or "").startswith(prefix):
                del cache[key]


def start(kwargs=None):
    # A PVD file change is new data: drop this PVD's disk caches (leaving
    # other Read PVD nodes warm) and cooked frames, then jump to first frame
    # when Set Playbar Range on Refresh is enabled.
    node = hou.pwd() if kwargs is None else kwargs["node"]
    _cancel_ahead(node.sessionId())
    watcher = _FOLLOW_WATCHERS.get(node.sessionId())
    if watcher is not None:
        watcher["last_pvd_key"] = None
        watcher["last_count"] = 0
    pvd_path = node.evalParm("PVD_file")
    _invalidate_pvd_caches(pvd_path)
    # Jump to the first frame before inspecting frame options so start() does
    # not inspect Houdini's default frame 1 only to discard it for frame 0.
    if hou.isUIAvailable() and pvd_path and (
            node.parm("update_playbar") is None
            or node.evalParm("update_playbar")):
        try:
            if read_pvd(pvd_path):
                first, last = playbar_range(node)
                hou.playbar.setUseIntegerFrames(True)
                hou.playbar.setFrameIncrement(1)
                hou.playbar.setFrameRange(first, last)
                hou.playbar.setPlaybackRange(first, last)
                hou.setFrame(first)
        except Exception:
            pass
    refresh(kwargs, force_clear_cache=True)
    # First look: colors spread over the result's values instead of the
    # 0..1 a new node starts with, and the model centered in the viewport.
    # Run auto_range_default before _autocenter_clip so frame 0's active block
    # is already warm in _VTU_CACHE when _autocenter_clip inspects its bounds.
    auto_range_default(node)
    _autocenter_clip(node)
    if node.parm("legend_mode") is not None and node.evalParm("legend_mode") in (1, 3):
        autoplace_legend({"node": node}, only_if_default=True)
    if node.parm("gnomon_show") is not None and node.evalParm("gnomon_show"):
        autoplace_gnomon({"node": node}, only_if_default=True)
    update_color_status({"node": node})
    _frame_after_load(node)


