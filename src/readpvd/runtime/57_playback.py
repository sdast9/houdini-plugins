"""Prepare only the visible playback steps, without changing Houdini time."""


def _playback_targets(node, bounds):
    """Yield each reachable step and its Cache SOP frame once, in order."""
    times = _pvd_times(node)
    if not times:
        return
    start, end = math.ceil(bounds[0]), math.floor(bounds[1])
    mapping = time_mapping(node)
    if mapping is None:
        for step in range(max(0, start), min(len(times), end + 1)):
            yield step, step
        return
    start = max(start, _frame_for_step(times, mapping, 0))
    end = min(end, _frame_for_step(times, mapping, len(times) - 1))
    if start > end:
        return
    first = _step_for_frame(times, mapping, start)
    last = _step_for_frame(times, mapping, end)
    if end - start < last - first:
        # A short playback range may jump over hundreds of thousands of
        # solver steps. Only visit what the playbar can actually show.
        previous = None
        for frame in range(start, end + 1):
            step = _step_for_frame(times, mapping, frame)
            if step != previous:
                canonical = _frame_for_step(times, mapping, step)
                if _step_for_frame(times, mapping, canonical) != step:
                    canonical = frame
                yield step, canonical
                previous = step
        return
    for step in range(first, last + 1):
        frame = _frame_for_step(times, mapping, step)
        # The playbar may hold one step for many frames or skip steps
        # between two whole frames. Follow the same mapping as step_shift.
        if _step_for_frame(times, mapping, frame) == step:
            yield step, frame


def preload_playback(kwargs):
    """Warm this reader's Cache SOP without moving the playhead."""
    node = kwargs["node"]
    if not node.evalParm("cache") or node.evalParm("follow_running"):
        _message("Turn on Cache Frames and turn off Follow Running Simulation first.")
        return
    if stale_cooked_frames(node):
        _message("Some result files have changed. Press Refresh before preloading.")
        return
    bounds = hou.playbar.playbackRange()
    targets = list(itertools.islice(_playback_targets(node, bounds),
                                    CACHE_FRAME_CEILING + 1))
    if not targets:
        _message("No output steps in the playback range. Check the PVD file and playbar.")
        return

    views = _cache_views(node)
    cache = node.node("view_cache" if views else "cache1")
    sid = node.sessionId()
    budget = _cache_budget_bytes(node)
    largest = _combined_frame_bytes(node)
    current = cache_frame(node)
    loaded = 0
    reason = ""
    started = time.monotonic()
    step = targets[0][0]
    try:
        with _progress("Preloading playback") as progress:
            for step, frame in targets:
                if loaded == CACHE_FRAME_CEILING or (loaded + 1) * largest > budget:
                    reason = "Cache limit reached. Narrow the playback range to focus on an interval."
                    break
                memory = _system_memory()
                if memory is not None and memory[1] < max(512 << 20, 2 * largest):
                    reason = "Stopped to leave memory for Houdini and other applications."
                    break
                progress.updateLongProgress(loaded / len(targets),
                                            f"Step {step}  •  {loaded} ready")
                # geometryAtFrame returns a frozen handle. Release it before
                # reading the next step so only the Cache SOP keeps frames.
                geo = cache.geometryAtFrame(frame)
                if geo is None or geo.findGlobalAttrib("topo_key") is None:
                    reason = f"Could not read step {step}. Use Check Sequence for details."
                    break
                largest = max(largest, int(geo.intrinsicValue("memoryusage")),
                              _combined_frame_bytes(node))
                del geo
                loaded += 1
    except hou.OperationInterrupted:
        reason = "Cancelled."
    except hou.Error:
        reason = f"Could not cache step {step}. Use Check Sequence for details."

    if loaded:
        # Leave the cache's info tree at the on-screen frame when available.
        # Querying an uncached frame here could evict a step just prepared.
        if any(frame == current for _, frame in targets[:loaded]):
            try:
                cache.geometryAtFrame(current)
            except hou.Error:
                pass
        _cache_contents(node, node.node("cache1"))
        with hou.undos.disabler():
            epoch = node.parm("cache_epoch")
            epoch.set(epoch.eval() + 1)
    seconds = time.monotonic() - started
    summary = (f"Prepared {loaded} playback step{'s' if loaded != 1 else ''} "
               f"in {seconds:.1f} s. {reason}").strip()
    if hou.isUIAvailable():
        hou.ui.setStatusMessage(summary, hou.severityType.Message)
    else:
        print(summary)
    return summary
