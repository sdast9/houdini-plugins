"""Named Gmsh measurements survive reload and do not generate supports."""
import json
from pathlib import Path
import sys
import tempfile

import hou

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_polyfem_batch_a import _write_cube_msh_with_surfaces, TYPE, BASE


def snapshot(node):
    plan = node.hdaModule().resolve_sidesets(node, 1, 1)
    return {
        item["label"]: (sorted(map(int, item["members"])), item["conditions"])
        for item in plan["sets"]}


def test_named_sets(work):
    msh = work / "labeled cube.msh"
    _write_cube_msh_with_surfaces(str(msh))
    obj = hou.node("/obj")
    n = obj.createNode(TYPE, "gmsh_measurements")
    m = n.hdaModule()
    n.setParms({"working_dir": str(work) + "/", "file_location1": str(msh)})
    n.parm("file_location1").pressButton()
    kw = dict(node=n, script_multiparm_index="1", measurement_only=True)
    # Do not mix cached geometry and same-shaped but different source labels.
    msh = Path(n.evalParm("file_location1"))
    raw = msh.read_bytes()
    msh.write_bytes(raw.replace(b"top_load", b"top_test"))
    assert not m.create_gmsh_sidesets(kw)
    assert n.evalParm("sideset_selection1_1") == 0
    msh.write_bytes(raw)
    assert sorted(row["tag"] for row in m.create_gmsh_sidesets(kw)) == [10, 20]
    assert not m.create_gmsh_sidesets(kw)
    orig = snapshot(n)
    assert set(orig) == {"bottom_fixed", "top_load"}, orig
    assert all(len(members) == 2 and not bcs for members, bcs in orig.values())
    assert len({member for members, _ in orig.values() for member in members}) == 4
    n.parm("sideset_label1_1_2").set("Top with no support")
    saved = snapshot(n)
    path = Path(m.build_params(n))
    data = json.loads(path.read_text())
    assert not data.get("boundary_conditions", {}).get("dirichlet_boundary")
    rec = json.loads((path.parent / "hda_scene.json").read_text())
    assert len(rec["force_sets"]) == 2
    for item in rec["force_sets"]:
        assert any(name in item["label"] for name in saved)
        assert len(item["faces"]) == 2 and len(item["vertices"]) == 4
        assert not item["conditions"]
    new = obj.createNode(TYPE, "from_file")
    new.parm("old_input_dir").set(str(path))
    new.hdaModule().read_params({"node": new})
    assert snapshot(new) == saved, (new.evalParm("import_report"), snapshot(new), saved)
    assert "$" not in m._boundary_label("x$HIP/foo") and chr(96) not in m._boundary_label(chr(96))
    print("PASS two named sets, face IDs, no unintended constraints, edit and reload, stale file")


if __name__ == "__main__":
    for filename in ("sop_MSH_Reader.3.0.hdanc", "object_stevenabramowitch.dev.PolyFEM.2.0.hdanc"):
        hou.hda.installFile(str(Path(BASE) / filename), force_use_assets=True)
    with tempfile.TemporaryDirectory(prefix="named_surfaces_") as folder:
        test_named_sets(Path(folder))
