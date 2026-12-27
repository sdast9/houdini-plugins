"""Paired simulations, ambiguity refusals and persistent point histories in Houdini."""
import csv
import json
import os
from pathlib import Path
import tempfile
from xml.sax.saxutils import quoteattr
import hou
import numpy as np

from test_readpvd_review_fixes_batch2 import BASE, TET, new_reader, piece, write_vtu
from test_readpvd_review_fixes_r2 import bundle


def collection(folder, times):
    path = folder / "series.pvd"
    rows = "".join(f"<DataSet timestep='{t}' file={quoteattr(f'step_{i}.vtm')}/>"
                   for i, t in enumerate(times))
    path.write_text("<VTKFile type='Collection'><Collection>" + rows + "</Collection></VTKFile>")
    return path


def system(folder, length="m"):
    file = folder / "run-manifest.json"
    file.write_text(json.dumps({"input": {"units": {"mass": "kg", "length": length, "time": "s"}}}))
    return file


def frame(folder, i, values, points=TET, body=7, ids=(11, 12, 13, 14), conn=None, field="stress"):
    fields = {field: values, "solution": np.zeros((4, 3)), "body_ids": [body] * 4, "node_ids": ids}
    volume = write_vtu(folder / f"volume{i}.vtu", piece(points, point_fields=fields, conn=conn))
    surface = write_vtu(folder / f"surface{i}.vtu", piece(
        points[:3], 5, {"stress": np.arange(3) + 30, "body_ids": [body] * 3}))
    bundle(folder / f"step_{i}.vtm", Volume=volume, Surface=surface)
    return volume


def fixtures(root):
    current = root / "Current"
    other = root / "Reference"
    for folder in (current, other):
        folder.mkdir()
        system(folder)
    for i in range(4):
        frame(current, i, np.arange(4) + 2 + 4 * i)
    for i in range(3):
        frame(other, i, np.arange(4) + 2 * i)
    return collection(current, [0, .25, .5, .75]), collection(other, [0, .5, .8])


def display(node, step):
    hou.setFrame(step)
    sop = node.node("OUT_result")
    sop.cook(force=True)
    assert not sop.errors(), sop.errors()
    g = sop.geometry()
    assert g is not None and g.intrinsicValue("pointcount") == 4
    np.testing.assert_array_equal(g.pointFloatAttribValues("stress"), np.arange(4) + 2 + 4 * step)
    return np.asarray(g.pointFloatAttribValues("for_color"))


def cached_status(current, other):
    node, m = new_reader("cache_labels", current)
    node.setParms({"reference_enable": 1, "reference_source": "result", "reference_pvd": str(other),
                   "cache": 1, "cache_view": 1, "cache_memory_gb": .5, "smooth_field": 0,
                   "reference_mode": "difference", "color_attrib": "stress"})
    view = node.node("OUT_color_source")
    comparison = node.node("reference_comparison")
    for step in (0, 1, 2, 1, 0):
        hou.setFrame(step)
        geometry = view.geometry()
        status = node.evalParm("reference_status")
        assert geometry.attribValue("readpvd_comparison_note") == status
        assert ("No match" if step == 1 else f"Step {step} at") in status
        if step == 2:
            count = comparison.cookCount()
    assert comparison.cookCount() == count
    summary = m.cache_status_text(node)
    assert "3 finished views" in summary, summary
    node.destroy()
    print("PASS backwards playback retains per-view time, missing status and separate cache sizes")


def paired(node, m, current, other):
    node.setParms({"reference_enable": 1, "reference_source": "result", "reference_pvd": str(other),
                   "color_attrib": "stress", "reference_mode": "difference", "field_units": "Pa",
                   "show_multi_blocks": 1, "multi_surface_show": 1})
    node.updateParmStates()
    assert node.parm("reference_frame").isHidden() and not node.parm("reference_pvd").isHidden()
    np.testing.assert_equal(display(node, 0), [2] * 4)
    assert np.isnan(display(node, 1)).all() and "No match" in node.evalParm("reference_status")
    np.testing.assert_equal(display(node, 2), [8] * 4)
    assert "reference 1" in node.evalParm("reference_status")
    assert "Difference" in m.legend_title_text(node)
    assert "Current / reference: 12 / 4" in m.probe_readout(node, 2)[1]
    assert np.isnan(display(node, 3)).all()
    node.setParms({"reference_match": "nearest", "reference_gap": .1})
    np.testing.assert_equal(display(node, 3), [10] * 4)
    node.parm("reference_gap").set(.3)
    assert np.isnan(display(node, 1)).all() and "Ambiguous" in node.evalParm("reference_status")
    node.setParms({"reference_match": "exact", "reference_mode": "percent"})
    pct = display(node, 0)
    assert np.isnan(pct[0])
    np.testing.assert_allclose(pct[1:], 200. / np.arange(1, 4), rtol=1e-6)
    node.setParms({"reference_mode": "difference", "reference_match": "nearest",
                   "reference_gap": .1})
    values = list(m._scan_frames(node, str(current)))
    assert values[1][-1] is None
    for i, expected in [(0, 2), (2, 8), (3, 10)]:
        np.testing.assert_equal(values[i][-1], [expected] * 4)
    m.autoscale_all({"node": node})
    assert node.evalParm("color_min") == 2 and node.evalParm("color_max") == 10
    print("PASS exact time, bounded nearest, missing, tie, percent, ranges, raw attributes and probe")


def refresh(node):
    node.hdaModule().refresh({"node": node}, force_clear_cache=True)


def mismatches(node, m, current, other):
    base = other.parent
    system(base, "mm")
    node.parm("reference_assume_units").set(1)
    refresh(node)
    assert np.isnan(display(node, 2)).all() and "Different unit systems" in node.evalParm("reference_status")
    (base / "run-manifest.json").unlink()
    node.parm("reference_assume_units").set(0)
    refresh(node)
    assert np.isnan(display(node, 2)).all() and "Units missing" in node.evalParm("reference_status")
    node.parm("reference_assume_units").set(1)
    np.testing.assert_equal(display(node, 2), [8] * 4)
    system(base)
    node.parm("reference_assume_units").set(0)
    collection(base, [0, .5, .5])
    refresh(node)
    assert np.isnan(display(node, 2)).all() and "Ambiguous" in node.evalParm("reference_status")
    collection(base, [0, .5, .8])
    for mismatch in (dict(points=TET + 1), dict(conn=(1, 0, 2, 3)), dict(body=8),
                     dict(ids=[13, 12, 11, 14]), dict(field="missing"), dict(values=np.eye(4)[:, :3])):
        frame(base, 1, **dict({"values": np.arange(4) + 2}, **mismatch))
        refresh(node)
        invalid = display(node, 2)
        assert np.isnan(invalid).all(), (mismatch, invalid, node.evalParm("reference_status"))
    frame(base, 1, np.arange(4) + 2)
    refresh(node)
    np.testing.assert_equal(display(node, 2), [8] * 4)
    path = base / "volume1.vtu"
    st = path.stat()
    frame(base, 1, np.arange(4) + 4)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert 2. in m.stale_cooked_frames(node)
    m.refresh({"node": node})
    np.testing.assert_equal(display(node, 2), [6] * 4)
    frame(base, 1, np.arange(4) + 2)
    refresh(node)
    np.testing.assert_equal(display(node, 2), [8] * 4)
    print("PASS units, topology, coordinates, body and node IDs, duplicate time, shape, missing field, same-mtime refresh")


def probes(root, node, m, current, other):
    node.setParms({"clip_mode": 1, "clip_fill": 1})
    node.parmTuple("clip_direction").set((1., 0., 0.))
    node.parmTuple("clip_origin").set((.5, 0., 0.))
    for point, name in ((2, "apex"), (3, "rim")):
        assert m.probe_point(node, point)
        node.parm("probe_label").set(name)
        node.parm("save_probe").pressButton()
    assert len(m._saved_points(node)) == 2, node.evalParm("probe_history_status")
    node.parm("saved_probe").set("p1")
    node.parm("recall_probe").pressButton()
    assert node.evalParm("probe_point") == 2
    path = root / "linked.hipnc"
    old_path = node.path()
    hou.hipFile.save(str(path))
    hou.hipFile.clear(suppress_save_prompt=True)
    hou.hipFile.load(str(path), suppress_save_prompt=True)
    node = hou.node(old_path)
    m = node.hdaModule()
    assert node.evalParm("reference_pvd") == str(other) and len(m._saved_points(node)) == 2
    assert "Current / reference" in m.recall_point({"node": node})
    dest = root / "measurements.csv"
    node.parm("probe_history_path").set(str(dest))
    node.parm("export_probe_history").pressButton()
    assert dest.exists(), node.evalParm("probe_history_status")
    with dest.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 8 and rows[0]["name"] == "apex" and rows[1]["name"] == "rim"
    for row in rows:
        i, p = int(row["step"]), int(row["point_id"])
        assert float(row["current"]) == p + 2 + 4 * i
        if i == 1:
            assert not row["change"] and not row["displayed"] and "No match" in row["status"]
        else:
            assert float(row["change"]) == [2, 0, 8, 10][i]
            assert row["status"] == "OK" and row["comparison_units"] == "m, kg, s"
    system(other.parent).unlink()
    node.parm("reference_assume_units").set(1)
    node.parm("export_probe_history").pressButton()
    with dest.open() as f:
        confirmed = list(csv.DictReader(f))
    assert confirmed[0]["status"] == "OK" and confirmed[0]["comparison_units"] == "units confirmed by user"
    assert "No match" in confirmed[2]["status"] and not confirmed[2]["comparison_units"]
    node.parm("reference_assume_units").set(0)
    before = dest.read_bytes()
    system(other.parent, "cm")
    assert m.export_probe_history({"node": node}) is None and dest.read_bytes() == before
    system(other.parent)
    frame(current.parent, 2, np.arange(4) + 10, points=TET + 1.)
    assert m.recall_point({"node": node}) is None
    node.parm("remove_probe").pressButton()
    assert len(m._saved_points(node)) == 1
    print("PASS clipped point identity, HIP reopen, multiple linked histories, explicit gaps and prior file kept")


if __name__ == "__main__":
    hou.hda.installFile(str(BASE / "object_readPVD.1.0.hdanc"), force_use_assets=True)
    with tempfile.TemporaryDirectory(prefix="linked_runs_") as tmp:
        root = Path(tmp)
        a, b = fixtures(root)
        cached_status(a, b)
        n, module = new_reader("paired", a)
        paired(n, module, a, b)
        mismatches(n, module, a, b)
        probes(root, n, module, a, b)
