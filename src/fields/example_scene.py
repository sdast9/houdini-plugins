"""Build eight solved Fields & Flow examples in a new directory with hython.

hython src/fields/example_scene.py --solver /path/to/PolyFEM_bin --output ./FieldsDemo
"""
import argparse
import os
from pathlib import Path
import subprocess

import hou

TYPE = "stevenabramowitch::dev::PolyFEMFields::1.0"
LIBRARY = Path(__file__).resolve().parents[2] / "object_stevenabramowitch.dev.PolyFEMFields.1.0.hdanc"
CASES = (
    ("Stokes_Channel", "stokes", "Velocity and pressure", dict(show_vectors=1)),
    ("Navier_Stokes", "navier", "Crossflow with convection",
     dict(boundary_setup="custom", sidesets=1, side_name1="Crossflow", region1="all",
          flow_bc1="velocity", velocity11="y", velocity12="1", result_field="pressure", show_vectors=1)),
    ("Diffusion", "diffusion", "Scrub frames 1 to 21", dict(diffusivity=.2, fixed_range=1, frame_mode="playbar")),
    ("Thermal_Expansion", "thermo", "Motion shown at 100×", dict(deform=1, deform_scale=100.)),
    ("Poisson", "laplace", "Negative interior solution", dict(order=2, rhs="1", right="0")),
    ("Electrostatics", "electric", "Potential and electric field",
     dict(epsilon=2., boundary_setup="custom", sidesets=2, side_name1="Ground", region1="xmin",
          side_name2="Flux", region2="xmax", scalar_bc2="flux", value2="1", show_vectors=1)),
    ("Helmholtz", "helmholtz", "Real standing field",
     dict(mesh_source="square", divisions=8, order=2, wavenumber=2.6)),
    ("Biharmonic", "biharmonic", "Interior cutaway", dict(divisions=6)),
)


def solve(node):
    module = node.hdaModule()
    node.parm("run_background").pressButton()
    run = module._run_for(node)
    if not run:
        raise RuntimeError(node.evalParm("setup_report"))
    try:
        code = run["popen"].wait(timeout=180)
    except subprocess.TimeoutExpired:
        module.stop_run({"node": node})
        raise
    module.poll_runs()
    if code:
        raise RuntimeError(f"{node.name()} failed. See {node.evalParm('working_dir')}/output")
    if not module.view_results({"node": node}):
        raise RuntimeError(node.evalParm("result_report"))


def build(solver, folder):
    if hou.isUIAvailable() or hou.node("/obj").children():
        raise RuntimeError("Run with hython in a fresh process.")
    if not solver.is_file() or not os.access(solver, os.X_OK):
        raise ValueError(f"Choose an executable PolyFEM binary. Received {solver}")
    # The default current-HIP installation records this checkout in the
    # saved scene. Leave definition lookup to the recipient's scanned otls.
    hou.hda.installFile(str(LIBRARY), oplibraries_file="Scanned Asset Library Directories",
                        change_oplibraries_file=False, force_use_assets=True)
    folder.mkdir(parents=True, exist_ok=False)
    scene = folder / "PolyFEM_Fields_and_Flow.hipnc"
    hou.hipFile.setName(str(scene))
    hou.playbar.setFrameRange(1, 21)
    hou.playbar.setPlaybackRange(1, 21)
    hou.setFrame(21)
    obj = hou.node("/obj")
    nodes = []
    for i, (name, mode, comment, settings) in enumerate(CASES):
        node = obj.createNode(TYPE, name)
        node.setPosition(hou.Vector2(-4.48 + 4.8*(i//4), 1.04 - 1.08*(i%4)))
        node.setParms({"polyfem_bin": str(solver), "simulation": mode})
        node.setParms({k: value for k, value in settings.items() if k not in ("frame_mode", "result_field")})
        expected = folder / "polyfem" / name
        if Path(node.evalParm("working_dir")).resolve() != expected:
            raise RuntimeError(f"Unexpected run directory for {name}")
        solve(node)
        node.setParms({k: settings[k] for k in ("frame_mode", "result_field") if k in settings})
        geo = node.displayNode().geometry()
        if not geo or geo.attribValue("simulation") != mode:
            raise RuntimeError(f"Could not display {name}")
        node.setComment(comment)
        node.setGenericFlag(hou.nodeFlag.DisplayComment, True)
        node.setDisplayFlag(False)
        nodes.append(node)
        print(name, node.evalParm("live_field"), flush=True)
    for index, title, color in ((0, "Flow and heat", (.10, .23, .27)), (4, "Scalar fields", (.18, .18, .28))):
        box = obj.createNetworkBox()
        box.setComment(title)
        box.setColor(hou.Color(color))
        for node in nodes[index:index+4]:
            box.addItem(node)
        x = nodes[index].position()[0] - .18
        box.setBounds(hou.BoundingRect(x, -2.75, x+4.53, 1.52))
    note = obj.createStickyNote()
    note.setText("Fields & Flow   /   Show one blue display flag at a time.\n"
                 "Use Results to change fields, or Show Boundaries to inspect the mesh.")
    note.setTextColor(hou.Color((.88, .95, 1.)))
    note.setColor(hou.Color((.065, .14, .19)))
    note.setTextSize(.21)
    note.setPosition(hou.Vector2(-4.66, 1.97))
    note.setSize(hou.Vector2(9.33, .79))
    nodes[0].setDisplayFlag(True)
    nodes[0].setCurrent(True, clear_all_selected=True)
    hou.hipFile.save(str(scene))
    print(f"Saved {scene}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory for the HIP and all run folders")
    args = parser.parse_args()
    build(args.solver.expanduser().resolve(), args.output.expanduser().resolve())
