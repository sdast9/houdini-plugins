"""Bounded sequential reads. Only the foreground ever touches Houdini or its caches."""

import concurrent.futures
import threading


# Two independent lanes for the primary file and optional overlays. They are
# shared by all readers of this asset type. There is no queue of frames.
_AHEAD_LANES = {}
_AHEAD_STEPS = {}
_AHEAD_LIMIT = {"primary": 512 << 20, "layers": 192 << 20}


def _decode_ahead(keys, budget, cancelled, ready):
    """No Houdini calls. Only paths, file stamps, a byte limit and worker events."""
    # Large XML reads compete with the first redraw after a seek. Yield
    # up to 150 ms for this transition only. The requesting cook or a
    # cancellation wakes the worker immediately, even on a faster machine.
    if ready is not None:
        ready.wait(.150)
    meshes = []
    for key in keys:
        if cancelled.is_set():
            break
        path = key[0]
        try:
            # The bundled h5py installer needs the Houdini API. A foreground
            # HDF read must have initialized the binding before any worker.
            if _is_hdf(path) and "h5py" not in sys.modules:
                continue
            if _file_key(path) != key:
                continue
            mesh = read_hdf(path) if _is_hdf(path) else read_vtu(path)
            size = _mesh_nbytes(mesh)
            if size <= budget and _file_key(path) == key:
                meshes.append((key, mesh))
                budget -= size
            del mesh
        except Exception:
            # A partial write, corrupt or absent file must go through the
            # ordinary foreground reader for its own user-facing diagnosis.
            continue
    return () if cancelled.is_set() else meshes


def _cancel_ahead(sid, which=None):
    for lane, job in list(_AHEAD_LANES.items()):
        if (which is None or which == lane) and job["sid"] == sid:
            job["cancelled"].set()
            if job["ready"] is not None:
                job["ready"].set()
            job["future"].cancel()
            if job["future"].done():
                _AHEAD_LANES.pop(lane, None)
    for key in list(_AHEAD_STEPS):
        if key[0] == sid and (which is None or key[1] == which):
            _AHEAD_STEPS.pop(key, None)


def change_read_ahead(kwargs):
    _cancel_ahead(kwargs["node"].sessionId())


def _take_ahead(asset, path, step, lane, blocks):
    job = _AHEAD_LANES.get(lane)
    if job is None or asset.sessionId() != job["sid"]:
        return
    if job["step"] != step or path != job["path"] or job["blocks"] != tuple(blocks):
        # A repeated cook at the same step (e.g. editing a ramp) must not
        # throw away the next conforming read. A jump releases it.
        if job["origin"] != step or path != job["path"] or job["blocks"] != tuple(blocks):
            _cancel_ahead(job["sid"], lane)
        return
    if job["ready"] is not None:
        job["ready"].set()
    # Only wait for work this cook actually needs. A change of collection,
    # block selection or file cannot put obsolete data in the parsed LRU.
    try:
        if (job["cancelled"].is_set() or not asset.evalParm("cache")
                or not asset.evalParm("read_ahead") or asset.evalParm("follow_running")):
            return
        paths = _frame_block_paths(path, step)
        valid = {key for name, key in job["sources"]
                 if paths.get(name) and _file_key(paths[name]) == key}
        if not valid:
            return
        for key, mesh in job["future"].result():
            if (key in valid and not job["cancelled"].is_set()
                    and _file_key(key[0]) == key and key not in _VTU_CACHE):
                _remember(key, mesh)
    except (OSError, ET.ParseError, VtuParseError, ValueError,
            concurrent.futures.CancelledError):
        pass
    finally:
        if _AHEAD_LANES.get(lane) is job:
            if job["future"].done():
                del _AHEAD_LANES[lane]
            else:
                job["cancelled"].set()


def _read_next(asset, path, step, lane, blocks):
    """Start at zero or follow one adjacent step. Skip jumps and live solves."""
    sid = asset.sessionId()
    if (not asset.evalParm("cache") or not asset.evalParm("read_ahead")
            or asset.evalParm("follow_running")):
        _cancel_ahead(sid, lane)
        return
    identity = (path, tuple(blocks))
    previous = _AHEAD_STEPS.get((sid, lane))
    if previous and previous[:2] == (identity, step):
        return
    opening = previous is None and step == 0 and hou.isUIAvailable()
    delta = step - previous[1] if previous and previous[0] == identity else 0
    direction = 1 if opening else (delta if abs(delta) == 1 else 0)
    cursor = (identity, step, direction)
    _AHEAD_STEPS[sid, lane] = cursor
    if not direction:
        return
    target = step + direction
    if opening or (hou.isUIAvailable() and previous[2] != direction):
        # Keep initial loading and the first movement after a jump responsive.
        # Discard the request if the user moves again before this UI callback.
        def start():
            try:
                pending = _AHEAD_LANES.get(lane)
                if (_AHEAD_STEPS.get((sid, lane)) is cursor
                        and (pending is None or pending["cancelled"].is_set())
                        and asset.isDisplayFlagSet() and asset.evalParm("cache")
                        and asset.evalParm("read_ahead") and not asset.evalParm("follow_running")
                        and asset.evalParm("PVD_file") == path and entry_index(asset) == step):
                    _start_ahead(asset, path, step, lane, identity[1], target, not opening)
            except (hou.Error, OSError, RuntimeError, ValueError):
                pass
        try:
            hou.ui.postEventCallback(start)
        except (hou.Error, RuntimeError):
            pass
        return
    _start_ahead(asset, path, step, lane, blocks, target)


def _start_ahead(asset, path, step, lane, blocks, target, redraw=False):
    sid = asset.sessionId()
    job = _AHEAD_LANES.get(lane)
    if job:
        if not job["future"].done():
            return
        del _AHEAD_LANES[lane]
    budget = min(_AHEAD_LIMIT[lane], _cache_budget_bytes(asset) // (6 if lane == "primary" else 12))
    memory = _system_memory()
    if not memory or memory[1] < (1 << 30) + 3 * sum(_AHEAD_LIMIT.values()):
        return
    try:
        if target < 0 or target >= len(read_pvd(path)):
            return
        current = _frame_block_paths(path, step)
        following = _frame_block_paths(path, target)
        requests = []
        estimated = 0
        for name in blocks:
            if name not in current or name not in following:
                continue
            key = _file_key(following[name])
            if key in _VTU_CACHE or key[2] > budget:
                continue
            if lane == "layers":
                field = asset.evalParm("multi_" + name.lower() + "_field").strip()
                if _overlay_cache_key(asset, path, key, field) in _OVERLAY_SAMPLE_CACHE:
                    continue
            mesh = _VTU_CACHE.get(_file_key(current[name]))
            if mesh is None or (_is_hdf(key[0]) and "h5py" not in sys.modules):
                continue
            size = _mesh_nbytes(mesh)
            if estimated + size <= budget:
                requests.append((name, key))
                estimated += size
        # Avoid spawning threads for tiny files. Do not keep an idle executor
        # attached to a saved scene, an HDA reload or an interactive session.
        if not requests or estimated < (1 << 20):
            return
        cancelled = threading.Event()
        yield_for_redraw = redraw and any(not _is_hdf(key[0]) for _, key in requests)
        ready = threading.Event() if yield_for_redraw else None
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="ReadPVD")
        try:
            future = executor.submit(_decode_ahead, tuple(k for _, k in requests),
                                     budget, cancelled, ready)
        finally:
            executor.shutdown(wait=False)
        _AHEAD_LANES[lane] = dict(sid=sid, path=path, step=target, sources=requests,
                                  origin=step, blocks=tuple(blocks),
                                  future=future, cancelled=cancelled, ready=ready)
    except (OSError, RuntimeError, ET.ParseError, ValueError):
        # Future data never makes the current step fail.
        return
