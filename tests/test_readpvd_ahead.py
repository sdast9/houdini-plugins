"""Direction, independent consumers, cancellation and source identity under read ahead."""
import os
from pathlib import Path
import tempfile
import threading
from unittest.mock import patch

import hou
from test_readpvd_multiblock import scene, reader, display, samples, points


def exercise(root):
    n, m = reader(root)
    n.setParms({"show_multi_blocks": 1, "cache": 1, "read_ahead": 1})
    env = m._read_next.__globals__
    lane = env["_AHEAD_LANES"]
    normal = m.read_vtu
    foreground = threading.get_ident()
    observed = []

    def decoder(file):
        observed.append((Path(file).name, threading.get_ident() == foreground))
        return normal(file)

    def step(k):
        hou.setFrame(k)
        display(n)
        assert m.entry_index(n) == k

    def reset():
        m.clear_cache({"node": n})
        m.clear_caches()
        m._bump_data_epoch(n)

    # Exercise the large-file path on compact deterministic inputs.
    with patch.dict(env, read_vtu=decoder, _mesh_nbytes=lambda mesh: 2 << 20,
                    _system_memory=lambda: (32 << 30, 15 << 30)):
        reset()
        step(0)
        assert not lane
        step(1)
        assert set(lane) == {"layers", "primary"}, lane
        for job in lane.values():
            assert job["step"] == 2 and job["future"].result(timeout=5)
        assert not any(Path(k[0]).name == "v2.vtu" for k in m._VTU_CACHE)
        assert ("v2.vtu", False) in observed
        assert {"s2.vtu", "p2.vtu", "c2.vtu"} <= {f for f, main in observed if not main}
        # Replace while the result is waiting, preserving size and mtime.
        target = root / "s2.vtu"
        old = target.stat()
        other = root / "other.vtu"
        other.write_bytes(target.read_bytes().replace(b"44.0", b"88.0"))
        assert other.stat().st_size == old.st_size
        os.utime(other, ns=(old.st_atime_ns, old.st_mtime_ns))
        os.replace(other, target)
        step(2)
        assert points(samples(n), "surface")[1].attribValue("readpvd_surface_value") == 88.
        assert observed.count(("v2.vtu", True)) == 0
        assert ("s2.vtu", True) in observed
        assert not lane
        reset()
        step(2)
        # The topology cook reads step 0. Simulate its eviction before the
        # reverse pass, since a resident mesh must never be read twice.
        m._VTU_CACHE.clear()
        step(1)
        assert set(lane) == {"primary", "layers"}, (lane, m._AHEAD_STEPS)
        jobs = list(lane.values())
        assert all(j["step"] == 0 for j in jobs)
        for j in jobs:
            j["future"].result(timeout=5)
        other_reader, _ = reader(root)
        assert all(j["sid"] == n.sessionId() for j in lane.values())
        other_reader.destroy()
        m.refresh({"node": n})
        assert not lane
        reset()
        with patch.dict(env, _system_memory=lambda: (32 << 30, 1 << 30)):
            step(0)
            step(1)
            assert not lane
        reset()
        n.parm("read_ahead").set(0)
        step(0)
        step(1)
        assert not lane
        n.parm("read_ahead").set(1)
        reset()
        step(0)
        step(1)
        assert lane
        jobs = list(lane.values())
        m.clear_cache({"node": n})
        for job in jobs:
            assert job["cancelled"].is_set()
        assert not any(key[0] == n.sessionId() for key in m._AHEAD_STEPS)
        sid = n.sessionId()
        n.destroy()
        assert not any(key[0] == sid for key in m._AHEAD_STEPS)
    print("PASS next, reverse, independent consumers, mutation, low memory and cancellation")


def queued_start(root):
    # The callback queue belongs to the GUI. Simulate delayed delivery so
    # races with edits and a deleted asset are deterministic in hython.
    from types import SimpleNamespace
    n, m = reader(root)
    n.setDisplayFlag(True)
    n.setParms({"cache": 1, "read_ahead": 1, "show_multi_blocks": 0})
    display(n)
    sid, path = n.sessionId(), n.evalParm("PVD_file")
    blocks = ("Volume",)
    env = m._read_next.__globals__
    lane = env["_AHEAD_LANES"]
    queue = []

    class Host:
        ui = SimpleNamespace(postEventCallback=queue.append)

        def isUIAvailable(self):
            return True

        def __getattr__(self, key):
            return getattr(hou, key)

    def schedule(index=0):
        m._read_next(n, path, index, "primary", blocks)

    with patch.dict(env, hou=Host(), _mesh_nbytes=lambda mesh: 2 << 20,
                    _system_memory=lambda: (32 << 30, 15 << 30)):
        m._cancel_ahead(sid)
        schedule()
        schedule()
        assert len(queue) == 1 and not lane
        n.parm("read_ahead").set(0)
        queue.pop()()
        assert not lane
        n.parm("read_ahead").set(1)
        m._cancel_ahead(sid)
        schedule()
        n.setDisplayFlag(False)
        queue.pop()()
        assert not lane
        n.setDisplayFlag(True)
        m._cancel_ahead(sid)
        schedule()
        schedule(2)
        queue.pop()()
        assert not lane and not queue
        m._cancel_ahead(sid)
        schedule()
        queue.pop()()
        job = lane["primary"]
        assert job["future"].result(timeout=5) and job["step"] == 1
        m._take_ahead(n, path, 1, "primary", blocks)
        assert not lane and any(Path(key[0]).name == "v1.vtu" for key in m._VTU_CACHE)
        key = next(k for k in m._VTU_CACHE if Path(k[0]).name == "v1.vtu")
        for abort in (False, True):
            m._VTU_CACHE.pop(key)
            m._start_ahead(n, path, 0, "primary", blocks, 1, redraw=True)
            delayed = lane["primary"]
            if abort:
                m._cancel_ahead(sid)
                assert delayed["cancelled"].is_set()
                if not delayed["future"].cancelled():
                    delayed["future"].result(timeout=5)
                assert key not in m._VTU_CACHE
            else:
                m._take_ahead(n, path, 1, "primary", blocks)
                assert key in m._VTU_CACHE
            assert delayed["ready"].is_set()
        m._cancel_ahead(sid)
        schedule()
        n.destroy()
        queue.pop()()
        assert not lane and (sid, "primary") not in m._AHEAD_STEPS
    print("PASS idle reads respect visibility, playhead, disabling and deletion")


def playback_activity(root):
    """Probe the per-cook lifetime without loading any platform APIs."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    n, m = reader(root)
    option = n.parm("sustain_playback")
    assert not option.eval() and not n.evalParm("mac_playback_ui")
    assert "mac_playback_ui" in option.parmTemplate().conditionals()[hou.parmCondType.HideWhen]
    assert "follow_running" in option.parmTemplate().conditionals()[hou.parmCondType.DisableWhen]
    n.setDisplayFlag(True)
    env = m.cook_frame.__globals__
    platform = SimpleNamespace(platform="darwin")
    api = Mock()
    stop = Mock()
    api.return_value.return_value = stop
    clock = Mock()
    clock.isPlaying.return_value = True
    desktop = Mock(return_value=True)
    runtime = SimpleNamespace(isUIAvailable=desktop, playbar=clock)
    data = Mock(return_value=73)

    with patch.dict(env, {"sys": platform, "hou": runtime, "_asset_of": lambda node: n,
                          "_mac_activity_api": api, "_cook_frame_data": data}):
        assert m.cook_frame(None) == 73
        option.set(1)
        for item, value in ((platform, "win32"), (platform, "linux")):
            item.platform = value
            assert m.cook_frame(None) == 73
        platform.platform = "darwin"
        desktop.return_value = False
        assert m.cook_frame(None) == 73
        desktop.return_value = True
        clock.isPlaying.return_value = False
        assert m.cook_frame(None) == 73
        clock.isPlaying.return_value = True
        n.setDisplayFlag(False)
        assert m.cook_frame(None) == 73
        n.setDisplayFlag(True)
        n.parm("follow_running").set(1)
        assert m.cook_frame(None) == 73
        n.parm("follow_running").set(0)
        with patch.dict(env, {"threading": Mock()}):
            assert m.cook_frame(None) == 73
        api.assert_not_called()
        assert m.cook_frame(None) == 73
        stop.assert_called_once_with()
        data.side_effect = RuntimeError("frame unavailable")
        try:
            m.cook_frame(None)
        except RuntimeError as exc:
            assert "frame unavailable" in str(exc)
        else:
            raise AssertionError("Frame exception was lost")
        assert stop.call_count == 2
        data.side_effect = None
        api.return_value = None
        assert m.cook_frame(None) == 73
        api.side_effect = OSError("host library unavailable")
        assert m.cook_frame(None) == 73
        assert stop.call_count == 2
    n.destroy()
    print("PASS optional desktop playback activity, cleanup and ordinary reads on unsupported hosts")


if __name__ == "__main__":
    asset = Path(__file__).resolve().parents[1] / "object_readPVD.1.0.hdanc"
    hou.hda.installFile(str(asset), oplibraries_file=None, force_use_assets=True)
    with tempfile.TemporaryDirectory(prefix="readpvd_ahead_") as tmp:
        root = Path(tmp)
        scene(root)
        exercise(root)
        queued_start(root)
        playback_activity(root)
