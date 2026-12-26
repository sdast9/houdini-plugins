"""Build a solved material and shape optimization workshop in a new folder.

hython src/fields/optimization_scene.py --solver /path/to/PolyFEM_bin --output ./Optimization
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import hou
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from example_scene import LIBRARY, TYPE, solve

CASES = (
    ("Fit_Modulus", "fit_material", "E from 60 to 100", dict(component="x")),
    ("Measured_Points", "fit_material", "Three measured vectors  ·  E = 125",
     dict(mesh_source="square", divisions=2, fit_nu=.3, show_vectors=1)),
    ("Rest_Length", "fit_shape", "Rest length from 1 to 1.1", dict(component="x")),
    ("Shaped_End", "fit_shape", "Change in unloaded shape  ·  ν = 0.3", dict(fit_nu=.3, component="x")),
)


def measured_points(node, folder, solver):
    """Produce the synthetic measurements in a distinct, strict forward solve."""
    module = node.hdaModule()
    plan = module.build_problem(node)
    reference = folder / "reference"
    src = reference / "input"
    src.mkdir(parents=True)
    (reference / "output").mkdir()
    module.write_domain(plan["original"], src, plan["ids"])
    state = plan["state"]
    state["materials"]["E"] = 125.
    state["output"]["paraview"]["file_name"] = "../output/known.pvd"
    (src / "params.json").write_text(json.dumps(state, indent=2) + "\n")
    with (reference / "forward.log").open("x") as handle:
        subprocess.run([str(solver), "-j", "params.json", "--max_threads", "1"],
                       cwd=src, stdout=handle, stderr=subprocess.STDOUT, check=True, timeout=90)
    field = module.read_vtu(str(reference / "output/known.vtu"))
    nodes = plan["original"]["points"]
    sorted_nodes, order = np.unique(nodes, axis=0, return_index=True)
    xyz, first = np.unique(field["points"], axis=0, return_index=True)
    np.testing.assert_array_equal(xyz, sorted_nodes)
    u = field["point_data"]["solution"][first[np.argsort(order)]]
    node.parm("measure_source").set("points")
    path = Path(module.measurement_template({"node": node}))
    with path.open() as handle:
        table = list(csv.reader(handle))
    for i in np.flatnonzero(nodes[:, 0] > 0.)[::2]:
        table[i+1][4:6] = list(u[i, :2])
    with path.open("w", newline="") as handle:
        csv.writer(handle).writerows(table)


def build(solver, folder):
    if hou.isUIAvailable() or hou.node("/obj").children():
        raise RuntimeError("Run with hython in a fresh process.")
    if not solver.is_file() or not os.access(solver, os.X_OK):
        raise ValueError(f"Choose an executable PolyFEM binary. Received {solver}")
    hou.hda.installFile(str(LIBRARY), oplibraries_file="Scanned Asset Library Directories",
                        change_oplibraries_file=False, force_use_assets=True)
    folder.mkdir(parents=True, exist_ok=False)
    scene = folder / "PolyFEM_Optimization.hipnc"
    hou.hipFile.setName(str(scene))
    obj = hou.node("/obj")
    nodes, last_frame = [], 1
    for i, (name, mode, caption, settings) in enumerate(CASES):
        node = obj.createNode(TYPE, name)
        node.setPosition(hou.Vector2(-4.78 + 5.1*(i//2), .9 - 1.2*(i%2)))
        node.setParms(dict(polyfem_bin=str(solver), simulation=mode, **settings))
        if Path(node.evalParm("working_dir")).resolve() != folder / "polyfem" / name:
            raise RuntimeError(f"Unexpected run directory for {name}")
        if name == "Measured_Points":
            measured_points(node, folder, solver)
        solve(node)
        report = node.hdaModule().show_fit_history({"node": node})
        last_frame = max(last_frame, len(report))
        if name == "Shaped_End":
            node.parm("result_field").set("shape_change")
        if mode == "fit_material":
            expected = 125. if name == "Measured_Points" else 100.
            if abs(report[-1]["E"]-expected) > 1.e-5:
                raise RuntimeError(f"{name} recovered an unexpected modulus.")
        if report[-1]["rms"] > 1.e-8:
            raise RuntimeError(f"{name} has a large final residual.")
        if not node.hdaModule().export_fit({"node": node}):
            raise RuntimeError(node.evalParm("fit_export_status"))
        node.parm("frame_mode").set("playbar")
        node.setComment(caption)
        node.setGenericFlag(hou.nodeFlag.DisplayComment, True)
        node.setDisplayFlag(False)
        nodes.append(node)
        print(name, node.evalParm("fit_report"), flush=True)
    hou.playbar.setFrameRange(1, last_frame)
    hou.playbar.setPlaybackRange(1, last_frame)
    hou.setFrame(last_frame)
    for start, title, color in ((0, "Fit a material", (.09, .26, .28)), (2, "Optimize a rest shape", (.19, .18, .31))):
        box = obj.createNetworkBox()
        box.setComment(title)
        box.setColor(hou.Color(color))
        for node in nodes[start:start+2]:
            box.addItem(node)
        left = nodes[start].position()[0] - .2
        box.setBounds(hou.BoundingRect(left, -1.2, left+4.84, 1.46))
    note = obj.createStickyNote()
    note.setText("PolyFEM   /   Optimization\nShow one blue display flag at a time. Scrub from frame 1 to see the initial model.\n"
                 "Open Results → Fit History and click the curve to inspect any iteration.")
    note.setTextColor(hou.Color((.89, .95, 1.)))
    note.setColor(hou.Color((.055, .14, .19)))
    note.setTextSize(.20)
    note.setPosition(hou.Vector2(-4.98, 1.88))
    note.setSize(hou.Vector2(9.94, 1.03))
    nodes[0].setCurrent(True, clear_all_selected=True)
    nodes[0].setDisplayFlag(True)
    hou.hipFile.save(str(scene))
    print(f"Saved {scene}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory for the HIP and all run folders")
    args = parser.parse_args()
    build(args.solver.expanduser().resolve(), args.output.expanduser().resolve())
