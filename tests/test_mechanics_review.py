"""Advisory setup and run monitoring, with no solver execution."""
from pathlib import Path
import json
import tempfile
from unittest.mock import patch

import hou
import numpy as np

from test_check_setup import Scene


def check_support(s):
    n, mod = s.node, s.mod
    assert n.parm("method").evalAsString() == "RobustArmijo"
    s.sideset("0", 0, "[0,0,0]")
    n.parm("grouptype1_1_1").set(1)
    assert "3 of 6 rigid motions free" in str(s.check("check"))
    assert "rigid motions" not in str(s.check("run"))
    p = n.node("null_1").geometry().points()
    line = [str(pt.number()) for pt in p if tuple(pt.position())[1:] == (0., 0.)]
    n.parm("basegroup1_1_1").set(" ".join(line))
    assert "1 of 6 rigid motions free" in str(s.check("check"))
    n.setParms({"grouptype1_1_1": 0, "basegroup1_1_1": "axis:-z:0.01",
                "units": 1, "length": "mm", "mass": "kg", "time": "s", "nu1_1": .499})
    report = s.check("check")
    assert not report["errors"] and not report["warnings"], report
    assert "remove all six" in str(report) and "nearly incompressible" in str(report)
    assert "kg/(mm)" in str(report)
    n.parm("quasistatic").set(0)
    assert "remove all six" not in str(s.check("check"))
    tri = np.array([[0, 2, 1, -1], [0, 1, 3, -1], [1, 2, 3, -1], [2, 0, 3, -1]])
    assert mod._pressure_edges(tri) == (0, 0)
    assert mod._pressure_edges(tri[1:]) == (3, 0)
    assert mod._pressure_edges(np.vstack((tri, tri[0]))) == (0, 3)
    assert mod._pressure_edges(np.array([[0, 1, 2, 3]])) == (4, 0)
    a = n.node("null_1").geometry()
    for offset, expected in [(.35, True), (1.5, False)]:
        b = hou.Geometry()
        b.merge(a)
        b.transform(hou.hmath.buildTranslate((offset,) * 3))
        assert bool(mod._surface_crossings(a, b)) == expected
    assert n.parm("run_monitor") is not None
    print("PASS pin, edge, clamp, open pressure, material and intersection checks")


def check_monitor(s):
    mod = s.mod
    path = Path(s.work) / "output" / "run-manifest.json"
    path.parent.mkdir(exist_ok=True)
    def step(k, t):
        return dict(step=k, time=t, contact={"active_count": 5},
                    termination={"iterations": 3}, wall_seconds=.5,
                    subsolves=[{"gradNorm": .0002}], outcome="accepted")
    items = [step(1, .5), step(2, 1.), step(3, 1.25)]
    doc = dict(steps=items, completion=dict(status="failed", peak_rss_mb=125.,
                                            message="Line search reached iteration limit"))
    path.write_text(json.dumps(doc))
    state = {}
    lines, rows = mod._monitor_snapshot(s.node, state)
    assert rows[-1][:7] == (3, 1.25, .25, 3, .0002, 5, .5)
    assert "Smaller time" in str(lines) and "125.0" in str(lines) and "supports" in str(lines), lines
    for reason, hint in [("singular", "rotation"), ("resource limit", "memory"),
                         ("intersect", "Mesh Report"), ("checkpoint", "destination")]:
        assert hint in mod._run_guidance(reason)
    assert not mod._run_guidance("some other message")
    fake = dict(output=str(path.parent), started=1000., result=None, progress=(3, 7, 1.25),
                pid=None, log=None, popen=None)
    with patch.dict(mod._runs(), {str(path.parent): fake}):
        lines, _ = mod._monitor_snapshot(s.node, state)
        assert "2 s left" in str(lines), lines
        fake["started"] = path.stat().st_mtime + 10
        assert not mod._monitor_snapshot(s.node, state)[1]
    path.write_text('{"steps":')
    assert not mod._monitor_snapshot(s.node, state)[1]
    path.write_text('{"steps":[{},null],"completion":null}')
    rows = mod._monitor_snapshot(s.node, state)[1]
    assert len(rows) == 1 and rows[0][4] is None
    assert len(mod._monitor_steps({"steps": items * 40})) == 60
    print("PASS latest recorded steps, gradient, contacts, ETA, diagnosis and stale/missing data")


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[1]
    for name in ("sop_MSH_Reader.3.0.hdanc", "object_stevenabramowitch.dev.PolyFEM.2.0.hdanc"):
        hou.hda.installFile(str(base / name), force_use_assets=True)
    with tempfile.TemporaryDirectory() as tmp:
        s = Scene(tmp, "review")
        with patch("subprocess.run") as launch:
            check_support(s)
            launch.assert_not_called()
        check_monitor(s)
