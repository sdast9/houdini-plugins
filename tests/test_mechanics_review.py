"""Advisory setup and run monitoring, with no solver execution."""
from pathlib import Path
import json
import tempfile
from unittest.mock import Mock, patch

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
    assert n.parm("solver").evalAsString() == "auto"
    plan = dict(face_vids=tri, face_ids=np.array([91, 91, 92, 92]), conditions={
        91: [("pressure_boundary", {"value": 3.0, "interpolation": [0, 1]})],
        92: [("pressure_boundary", {"interpolation": [0, 1], "value": 3.0})]})
    def pressure():
        warnings = []
        mod._pressure_review(n, 1, plan, warnings)
        return warnings
    assert not pressure(), "A uniform closed load can span named surfaces"
    assert mod._pressure_review(n, 1, plan, []) is None
    duplicate = dict(plan, face_vids=np.vstack([tri, tri[0]]),
                     face_ids=np.append(plan["face_ids"], 91))
    assert mod._pressure_review(n, 1, duplicate, []) is False
    plan["conditions"][92][0][1]["interpolation"] = [0, 2]
    warning, = pressure()
    assert mod._pressure_review(n, 1, plan, []) is True
    assert warning.count("4 open edges") == 2 and "nonsymmetric" in warning
    assert "0 nonmanifold" not in warning
    assert "Residual Backtracking" in warning and "SparseLU" in warning
    n.parm("method").set("ResidualBacktracking")
    warning, = pressure()
    assert "SparseLU" in warning and "Residual Backtracking" not in warning
    n.parm("solver").set("Eigen::SparseLU")
    warning, = pressure()
    assert "open edge" in warning and "SparseLU" not in warning
    assert not mod._pressure_settings("auto", "BFGS", "Armijo")
    assert not mod._pressure_settings("Eigen::LeastSquaresConjugateGradient", "Newton",
                                      "ResidualBacktracking")
    n.parm("method").set("RobustArmijo")
    n.parm("solver").set("auto")
    for sid in plan["conditions"]:
        plan["conditions"][sid] = [("pressure_cavity", {"value": 4})]
    assert len(pressure()) == 2 and all("cavity" in w for w in pressure())
    assert mod._pressure_review(n, 1, plan, []) is False
    a = n.node("null_1").geometry()
    for offset, expected in [(.35, True), (1.5, False)]:
        b = hou.Geometry()
        b.merge(a)
        b.transform(hou.hmath.buildTranslate((offset,) * 3))
        assert bool(mod._surface_crossings(a, b)) == expected
    assert n.parm("run_monitor") is not None
    print("PASS pin, edge, clamp, open pressure, material and intersection checks")


def check_pressure_actions(s):
    n, mod = s.node, s.mod
    s.sideset("0", 3, "4")
    before = {p.name: p.read_bytes() for p in Path(s.work).iterdir() if p.is_file()}
    names = ("method", "solver")
    tokens = lambda: tuple(n.parm(k).evalAsString() for k in names)
    initial = tokens()
    assert initial == ("RobustArmijo", "auto")
    options = mod._editable_pressure_options
    assert [o[0] for o in options(n)] == list(names)
    # Running Check Setup in a batch job never changes the menus.
    report = mod.check_setup_button({"node": n})
    assert not report["errors"] and "open edge" in str(report), report
    assert tokens() == initial
    ui = Mock()
    def select(index):
        ui.displayMessage.reset_mock()
        ui.displayMessage.return_value = index
        with patch.object(hou, "isUIAvailable", return_value=True), \
                patch.object(hou, "ui", ui, create=True):
            result = mod.check_setup_button({"node": n})
        ui.displayMessage.assert_called_once()
        prompt = ui.displayMessage.call_args.kwargs
        assert prompt["default_choice"] == prompt["close_choice"] == 0
        assert prompt["buttons"][0] == "Keep Settings"
        assert not prompt["details_expanded"] and "open edge" in prompt["details"]
        message, = ui.displayMessage.call_args.args
        assert "fresh folder" in message and "open edge" in message and "Note:" not in message
        return result, prompt["buttons"]
    _, actions = select(0)
    assert tokens() == initial and len(actions) == 3
    assert "Residual Backtracking" in actions[1] and "SparseLU" in actions[2]
    report, _ = select(1)
    assert tokens() == ("ResidualBacktracking", "auto")
    assert "Set Residual Backtracking" in str(report["notes"])
    assert "compare Eigen::SparseLU" in n.evalParm("check_report")
    assert "compare Residual Backtracking" not in n.evalParm("check_report")
    report, actions = select(1)
    assert len(actions) == 2 and "SparseLU" in actions[1]
    assert tokens() == ("ResidualBacktracking", "Eigen::SparseLU")
    assert not options(n)
    assert all("compare " not in w for w in report["warnings"] if "open edge" in w)
    assert "Set Eigen::SparseLU" in n.evalParm("check_report")
    for key, token in zip(names, initial):
        n.parm(key).set(token)
    select(2)
    assert tokens() == ("RobustArmijo", "Eigen::SparseLU")
    n.parm("solver").set("auto")
    n.parm("method").lock(True)
    assert [o[0] for o in options(n)] == ["solver"]
    n.parm("method").lock(False)
    n.parm("method").setExpression('ch("solver_nl")', language=hou.exprLanguage.Hscript)
    assert [o[0] for o in options(n)] == ["solver"]
    assert n.parm("method").getReferencedParm() == n.parm("solver_nl")
    n.parm("method").deleteAllKeyframes()
    n.parm("method").set("RobustArmijo")
    n.parm("extra_params_json").set('{"solver":{"linear":{"solver":"Eigen::SparseLU"}}}')
    assert not options(n)
    n.parm("extra_params_json").set("")
    with patch.dict(options.__globals__, {"active_run": lambda node: {"pid": 12}}):
        assert not options(n)
    assert tokens() == initial
    with patch.dict(options.__globals__, {"_resume_checkpoint": lambda node: "state.hdf5"}):
        assert not options(n)
    assert before == {p.name: p.read_bytes() for p in Path(s.work).iterdir() if p.is_file()}
    assert not (Path(s.work) / "input/params.json").exists()
    print("PASS explicit pressure choices, cancellation, batch, active and protected controls")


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
    assert "SparseLU" not in str(lines)
    bc = {"pressure_boundary": [{"value": "2*t"}]}
    record = dict(doc, input={"effective": {"boundary_conditions": bc}}, solver={
        "linear": {"solver": "Eigen::AccelerateLDLT"},
        "nonlinear": {"solver": "Newton", "line_search": "ResidualBacktracking"}})
    path.write_text(json.dumps(record))
    saved, _ = mod._monitor_snapshot(s.node)
    assert "AccelerateLDLT" in str(saved) and "ResidualBacktracking" in str(saved)
    assert "Eigen::SparseLU" in str(saved) and "compare Residual Backtracking" not in str(saved)
    record["solver"]["linear"]["solver"] = "Eigen::SparseLU"
    path.write_text(json.dumps(record))
    assert str(mod._monitor_snapshot(s.node)[0]).count("SparseLU") == 1
    record["solver"]["linear"] = None
    record["input"]["effective"] = []
    record["solver"]["nonlinear"]["line_search"] = {"invalid": True}
    assert mod._monitor_solver(record) == ("", "Newton", "", False)
    path.write_text(json.dumps(doc))
    assert rows[-1][-1] is None and mod._monitor_stop_label(rows[-1][-1]) == "—"
    slope = "Configured directional-derivative tolerance reached"
    other = "Search direction not a descent direction"
    gradient = "Gradient vector norm too small"
    # PolySolve uses the same integer status for two very different reasons.
    cases = [step(i, .5 * i) for i in range(1, 5)]
    for case, reason in zip(cases, [slope, other, gradient, None]):
        case["termination"].update(status=10 if reason != gradient else 5,
                                   termination_reason=reason)
    cases[1]["outcome"] = "failed"
    cases[-1]["subsolves"] = [{"termination_reason": slope, "gradNorm": .001}]
    path.write_text(json.dumps(dict(steps=cases, completion=dict(status="completed"))))
    lines, rows = mod._monitor_snapshot(s.node, state)
    assert [mod._monitor_stop_label(r[8]) for r in rows] == ["Slope", "Direction", "Gradient", "—"]
    assert "Step 1 stopped on slope" in str(lines) and "force balance" in str(lines), lines
    assert "Step 4 stopped" not in str(lines)
    full = mod._monitor_report("\n".join(lines), rows)
    assert full.count(slope) == full.count(other) == full.count(gradient) == 1, full
    assert mod._monitor_stop({"termination_reason": " \n\tx\ty "}) == "x y"
    assert mod._monitor_stop({"termination_reason": ["bad"]}) is None
    assert mod._monitor_stop_label("A new criterion") == "Other"
    # An inner Newton solve can stop on slope while the last stops on gradient.
    mixed = step(1, .1)
    mixed["termination"].update(termination_reason=gradient, directional_derivative=None)
    mixed["subsolves"] = [dict(status=10, termination_reason=other),
                          dict(termination_reason=slope, directional_derivative=-2.79636e-24),
                          dict(termination_reason=gradient)]
    end = step(2, .2)
    end["termination"].update(termination_reason=slope, directional_derivative=-1.65838e-23)
    end["subsolves"] = [end["termination"]]
    path.write_text(json.dumps(dict(steps=[mixed, end], completion=dict(status="completed"))))
    facts = []
    lines, snapshot = mod._monitor_snapshot(s.node, state, stop_details=facts)
    assert [r[8] for r in snapshot] == [gradient, slope] and all(len(r) == 9 for r in snapshot)
    assert "Step 2 stopped on slope" in str(lines) and "Step 1 stopped" not in str(lines)
    assert facts == [(None, 1, 2, -2.79636e-24), (-1.65838e-23, None, None, None)]
    tip = mod._monitor_stop_tip(snapshot[0][8], facts[0])
    assert gradient in tip and "subsolve 2" in tip and "-2.79636e-24" in tip
    assert "-1.65838e-23" in mod._monitor_stop_tip(slope, facts[1])
    copied = mod._monitor_report("Summary", snapshot, facts)
    assert "Final directional derivative" in copied and "Earlier slope stops" in copied
    assert "\t—\t1\t2\t-2.79636e-24" in copied and "\t-1.65838e-23\t—\t—\t—" in copied
    assert all(len(line.split("\t")) == 13 for line in copied.splitlines()[-3:])
    for bad in (None, "1", True, float("inf"), float("nan"), 10**600, []):
        assert mod._monitor_stop_details({"directional_derivative": bad}, [bad]) == (None,) * 4
    assert mod._monitor_stop_details({"directional_derivative": 0.0}, None)[0] == 0
    assert mod._monitor_stop_details({}, [dict(status=10), {}, False]) == (None,) * 4
    assert mod._monitor_stop_details({}, [dict(termination_reason=slope), {}, dict(termination_reason=slope), {}]) == (None, 2, 3, None)
    trimmed = mod._monitor_steps(dict(steps=[None, mixed, False, end]), count=1, stop_details=facts)
    assert len(trimmed) == len(facts) == 1 and facts[0][0] == -1.65838e-23
    # An accepted Newton stop and a converged lagging update are independent.
    before = [step(i, .5 * i) for i in range(1, 5)]
    for x, result in zip(before, ("not converged", "converged", "pending", "not applicable")):
        x["lagging"] = dict(state=result, iteration=5,
                            updated_lag_residual_norm_objective=3.64e-11,
                            tolerance=6.25e-12)
    before[0]["termination"].update(termination_reason=gradient, iterations=0)
    before[0]["subsolves"] = [dict(iterations=i, gradNorm=1e-9) for i in (6, 2, 1, 1, 0)]
    before[1]["subsolves"] = [dict(iterations=3), dict(gradNorm=2e-6)]
    before[1]["lagging"]["updated_lag_residual_norm_objective"] = 1e-14
    before[2]["outcome"] = "failed_attempt"
    after = [step(i, .5 * i) for i in range(5, 67)]
    path.write_text(json.dumps(dict(steps=before, completion=dict(status="completed"))))
    lines, rows = mod._monitor_snapshot(s.node, state)
    assert "1 accepted step (first at step 1)" in str(lines) and rows[0][8] == gradient
    assert mod._monitor_snapshot(s.node, state) == (lines, rows)
    assert rows[0][3:5] == (10, 1e-9) and rows[1][3:5] == (None, 2e-6)
    assert mod._monitor_iterations([{"iterations": 17}], {"iterations": 0}, False) == 0
    assert mod._monitor_iterations([], {"iterations": False}, True) is None
    assert [r[9][0] if r[9] else None for r in rows] == ["not converged", "converged", "pending", None]
    assert "Residual 3.64e-11" in mod._monitor_lag_tip(rows[0][9])
    copied = mod._monitor_report("\n".join(lines), rows)
    assert "not converged\t5\t3.64e-11\t6.25e-12" in copied
    assert all(len(line.split("\t")) == 13 for line in copied.splitlines()[-5:])
    # No stale detail column, but retain the warning beyond the latest 60 entries.
    path.write_text(json.dumps(dict(steps=before + after)))
    lines, rows = mod._monitor_snapshot(s.node, state)
    assert len(rows) == 60 and all(len(row) == 9 for row in rows)
    assert "1 accepted step" in str(lines)
    before[0]["outcome"] = "failed_attempt"
    path.write_text(json.dumps(dict(steps=before)))
    assert "Lagging did not converge" not in str(mod._monitor_snapshot(s.node, state)[0])
    for value in (None, "bad", False, [], {"state": ["converged"]}, {"state": "future"}):
        assert mod._monitor_lag({"lagging": value}) is None
    assert mod._monitor_lag({"lagging": dict(state="pending", iteration=False, tolerance=-1,
                            updated_lag_residual_norm_objective=float("inf"))}) == ("pending", None, None, None)
    path.write_text(json.dumps(doc))
    exception = "[SparseRegularizedNewton][ResidualBacktracking] Reached iteration limit (limit=500)"
    failed = dict(step=3, outcome="failed_attempt", termination={"exception": exception},
                  rollback={"performed": True, "verified": True})
    record = dict(doc, steps=items[:2] + [failed])
    def failure():
        path.write_text(json.dumps(record))
        return mod._monitor_snapshot(s.node)
    lines2, rows2 = failure()
    assert "Step 3 failed" in str(lines2) and "verified rollback" in str(lines2)
    assert rows2[-1][8] == exception and mod._monitor_stop_label(exception) == "Iteration limit"
    assert rows2[-1][3] is None  # The configured limit gives no measured iteration count.
    failed.update(termination=None, error="Line search failed at iteration 12")
    failed["rollback"]["verified"] = False
    lines2, rows2 = failure()
    assert mod._monitor_stop_label(rows2[-1][8]) == "Line search"
    assert "without confirmed recovery" in str(lines2) and "verified rollback" not in str(lines2)
    failed["rollback"] = {"performed": False, "verified": True}
    assert "rollback" not in str(failure()[0]).lower()
    cases[0]["outcome"] = "failed"
    path.write_text(json.dumps(dict(steps=cases, completion=dict(status="failed"))))
    assert "stopped on slope" not in str(mod._monitor_snapshot(s.node, state)[0])
    path.write_text(json.dumps(doc))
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
            check_pressure_actions(Scene(tmp, "open"))
            launch.assert_not_called()
        check_monitor(s)
