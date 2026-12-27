"""A finished-view hit must preserve values. Display edits must invalidate a hit."""
from pathlib import Path
import tempfile
import hou
from test_readpvd_multiblock import scene, reader, display, points


def exercise(n, m):
    n.setParms({"cache": 1, "show_multi_blocks": 1, "cache_view": 1, "cache_memory_gb": .5})
    assert m._cache_views(n)
    view = n.node("measure_view")
    frame = n.node("frame_data")
    def snapshot(k):
        hou.setFrame(k)
        g = display(n)
        return (g.pointCount(), g.primCount(), g.pointFloatAttribValuesAsString("P"),
                g.pointFloatAttribValuesAsString("Cd"), g.pointIntAttribValuesAsString("readpvd_block_row"))
    original = [snapshot(k) for k in range(3)]
    assert len({r[2] for r in original}) == 3
    previous = view.cookCount(), frame.cookCount()
    assert [snapshot(k) for k in range(3)] == original
    assert previous == (view.cookCount(), frame.cookCount())
    assert m._combined_frame_bytes(n) > m._CACHE_FRAME_BYTES[n.sessionId()]
    assert "view" in m.cache_status_text(n)
    n.parmTuple("multi_surface_range").set((-12., 70.))
    for k in range(3):
        changed = snapshot(k)
        assert original[k][2] == changed[2] and original[k][3] != changed[3]
    assert frame.cookCount() == previous[1]
    n.parmTuple("multi_surface_range").set((-1., 2.))
    n.parm("multi_contact_show").set(0)
    assert snapshot(0)[0] < original[0][0] and not points(display(n), "contact")
    n.parm("multi_contact_show").set(1)
    n.parm("show_deformed").set(0)
    assert snapshot(2)[2] != original[2][2]
    n.parm("show_deformed").set(1)
    n.parm("clip_mode").set(1)
    n.parmTuple("clip_direction").set((1., 0., 0.))
    n.parmTuple("clip_origin").set((.5, 0., 0.))
    assert snapshot(0)[0] != original[0][0]
    n.parm("clip_mode").set(0)
    assert [snapshot(k) for k in range(3)] == original
    m.clear_cache({"node": n})
    assert not m._VIEW_FRAME_BYTES
    hou.playbar.setFrameRange(0, 2)
    hou.playbar.setPlaybackRange(0, 2)
    hou.setFrame(1)
    assert "Prepared 3 playback steps" in m.preload_playback({"node": n})
    assert hou.frame() == 1
    before = view.cookCount()
    assert [snapshot(k) for k in range(3)] == original
    assert view.cookCount() == before
    n.parm("cache_memory_gb").set(.0000001)
    assert all(m.cache_frame_limit(n.node(name)) == 1 for name in ("view_cache", "cache1"))
    n.parm("cache_view").set(0)
    m.toggle_view_cache({"node": n})
    assert not m._cache_views(n)
    assert not m._VIEW_FRAME_BYTES
    sid=n.sessionId()
    n.destroy()
    assert sid not in m._VIEW_FRAME_BYTES
    print("PASS playback, edits, clipping, bounds and cleanup")


if __name__ == "__main__":
    asset = Path(__file__).resolve().parents[1] / "object_readPVD.1.0.hdanc"
    hou.hda.installFile(str(asset), oplibraries_file=None, force_use_assets=True)
    with tempfile.TemporaryDirectory(prefix="readpvd_view_") as tmp:
        root = Path(tmp)
        scene(root)
        exercise(*reader(root))
