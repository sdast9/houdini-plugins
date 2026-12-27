"""Provenance, solid/skin numbering and quality in a fresh Houdini session."""
from pathlib import Path
import hashlib
import tempfile
import hou
import numpy as np


def mixed(path):
    xyz = [(0.123456789123, 0, 0), (1.123456789123, 0, 0),
           (.123456789123, 1, 0), (.123456789123, 0, 1),
           (3, 0, 0), (4, 0, 0), (4, 1, 0), (3, 1, 0),
           (3, 0, 1), (4, 0, 1), (4, 1, 1), (3, 1, 1)]
    tags = [81, 51, 70, 32, 6, 13, 17, 24, 90, 36, 64, 19]
    elements = ["102 2 2 31 4 81 70 51", "206 3 2 41 7 6 24 17 13",
                "317 4 2 10 9 81 51 70 32", "478 5 2 11 13 6 13 17 24 90 36 64 19"]
    with path.open("w") as f:
        f.write('$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n4\n')
        f.write('2 31 "Clamp"\n2 41 "Pressure"\n3 10 "Tetra tissue"\n3 11 "Cube"\n')
        f.write("$EndPhysicalNames\n$Nodes\n12\n")
        for i, p in zip(tags, xyz):
            print(i, *p, file=f)
        f.write("$EndNodes\n$Elements\n4\n" + "\n".join(elements) + "\n$EndElements\n")
    return tags, np.array(xyz)


def nodes(root, source):
    net = hou.node("/obj").createNode("geo")
    reader = net.createNode("MSH_Reader::3.0", exact_type_name=True)
    reader.setParms(dict(File=str(source), import_surfaces=1, create_groups=1))
    writer = net.createNode("writeMSH::2", exact_type_name=True)
    writer.setInput(0, reader)
    writer.parm("file_to_save").set(str(root / "copy.msh"))
    return net, reader, writer


def refuses(node, detail):
    path = Path(node.evalParm("file_to_save"))
    before = path.read_bytes() if path.exists() else None
    try:
        node.hdaModule().save_geo(node)
    except hou.NodeError as exc:
        assert detail.lower() in str(exc).lower(), str(exc)
    else:
        raise AssertionError(f"Expected a refusal for {detail}")
    assert (path.read_bytes() if path.exists() else None) == before


def exercise(root):
    src = root / "original.msh"
    tags, xyz = mixed(src)
    net, r, w = nodes(root, src)
    g = r.geometry()
    assert g and not r.errors(), r.errors()
    assert g.findPrimAttrib("msh_scaled_jacobian") is None
    assert g.attribValue("msh_source_sha256") == hashlib.sha256(src.read_bytes()).hexdigest()
    r.setParms(dict(inspect_shape=1, shape_threshold=.8, show_shape=1))
    g = r.geometry()
    assert g is not None and not r.errors(), r.errors()
    np.testing.assert_allclose(g.primFloatAttribValues("msh_scaled_jacobian")[:2], [2**-.5, 1.])
    np.testing.assert_allclose(g.primFloatAttribValues("msh_edge_ratio")[:2], [2**-.5, 1.])
    assert g.findPrimGroup("msh_low_quality").primCount() == 1
    assert g.findPrimAttrib("Cd")
    cooks = r.node("read_msh").cookCount()
    r.parm("shape_threshold").set(.5)
    assert not r.geometry().findPrimGroup("msh_low_quality").primCount()
    assert "0 below" in r.hdaModule().mesh_report({"node": r})
    assert cooks == r.node("read_msh").cookCount(), "threshold triggered file parsing"
    w.updateParmStates()
    assert w.parm("export_mode").evalAsString() == "linear"
    assert w.parm("source_override").isHidden()
    w.parm("export_mode").set("preserve")
    w.updateParmStates()
    assert not w.parm("source_override").isHidden() and w.parm("tag_attribute").isHidden()
    m = w.hdaModule()
    stats = m.check_mesh(w)
    dest = root / "copy.msh"
    assert stats["n_moved"] == 0 and not dest.exists()
    assert m.save_geo(w) and dest.read_bytes() == src.read_bytes()
    w.parm("file_to_save").set(str(src))
    refuses(w, "different destination")
    w.parm("file_to_save").set(str(dest))
    override = root / "other.msh"
    override.write_bytes(src.read_bytes().replace(b'Clamp', b'Clasp'))
    w.parm("source_override").set(str(override))
    refuses(w, "changed since import")
    override.write_bytes(src.read_bytes())
    assert m.save_geo(w) and dest.read_bytes() == src.read_bytes()
    w.parm("source_override").set("")
    edit = net.createNode("attribwrangle")
    edit.setInput(0, r)
    edit.setParms({"class": 1, "snippet": "i@msh_physical_tag += 1;"})
    w.setInput(0, edit)
    refuses(w, "msh_physical_tag")
    edit.setParms({"class": 2, "snippet": "if (@ptnum == 0) i@msh_pt_id = 51;"})
    refuses(w, "unique")
    edit.parm("snippet").set("if (@ptnum == 1) @P.x += 0.25;")
    refuses(w, "positions changed")
    w.parm("move_nodes").set(1)
    assert m.save_geo(w)
    moved = m.read_msh(str(dest))
    assert np.array_equal(moved["node_tags"], tags)
    assert moved["points"][1, 0] == w.geometry().point(1).position()[0]
    assert np.array_equal(moved["points"][[0, 2, 3]], xyz[[0, 2, 3]])
    assert src.read_bytes().split(b"$Elements")[1] == dest.read_bytes().split(b"$Elements")[1]
    w.setInput(0, r)
    w.parm("export_mode").set("tagged")
    w.updateParmStates()
    assert not w.parm("source_override").isHidden() and not w.parm("tag_attribute").isHidden()
    assert w.evalParm("source_precision")
    r.parm("import_surfaces").set(0)
    refuses(w, "Import Physical Surfaces")
    r.parm("import_surfaces").set(1)
    w.parm("file_to_save").set(str(src))
    refuses(w, "protect the original")
    w.parm("file_to_save").set(str(dest))
    stats = m.check_mesh(w)
    assert (stats["n_hexes"], stats["n_tets"], stats["n_skin"], stats["n_surface_names"]) == (1, 1, 2, 2)
    assert m.save_geo(w)
    result = m.read_msh(str(dest))
    assert result["version"] == "4.1" and result["physical_names"] == m.read_msh(str(src))["physical_names"]
    assert sorted(result["node_tags"]) == sorted(tags)

    def coords(data):
        return data["points"][np.argsort(data["node_tags"])]
    assert stats["original_components"] == 3 * len(tags)
    np.testing.assert_array_equal(coords(result), xyz[np.argsort(tags)])
    w.setInput(0, edit)
    edit.parm("snippet").set("if (@ptnum == 1) @P.y += 0.25;")
    assert m.check_mesh(w)["original_components"] == 3 * len(tags) - 1
    assert m.save_geo(w)
    expected = xyz.copy()
    expected[1, 1] += .25
    np.testing.assert_array_equal(coords(m.read_msh(str(dest))), expected[np.argsort(tags)])
    w.setInput(0, r)
    w.parm("source_override").set(str(override))
    w.parm("file_to_save").set(str(override))
    refuses(w, "protect the original")
    w.parm("file_to_save").set(str(dest))
    override.write_bytes(src.read_bytes().replace(b'Clamp', b'Clasp'))
    refuses(w, "changed since import")
    w.parm("source_precision").set(0)
    w.updateParmStates()
    assert w.parm("source_override").isHidden()
    assert m.save_geo(w)
    np.testing.assert_array_equal(coords(m.read_msh(str(dest))), xyz[np.argsort(tags)].astype(np.float32))
    w.parm("source_precision").set(1)
    override.write_bytes(src.read_bytes())
    assert m.save_geo(w)
    np.testing.assert_array_equal(coords(m.read_msh(str(dest))), xyz[np.argsort(tags)])
    print("PASS restored precision, one edited component, source identity and explicit SOP positions")
    assert {k: c["entity"].tolist() for k, c in result["cells"].items()} == {
        "tet": [10], "hex": [11], "tri": [31], "quad": [41]}
    _, second, exact = nodes(root, dest)
    second.cook(force=True)
    exact.setParms(dict(file_to_save=str(root / "next.msh"), export_mode="preserve"))
    assert exact.hdaModule().save_geo(exact)
    assert dest.read_bytes() == (root / "next.msh").read_bytes()
    print("PASS mixed cells, names, quality, source identity, selective updates and 4.1")


def install():
    here = Path(__file__).resolve().parents[1]
    for filename in ("sop_MSH_Reader.3.0.hdanc", "sop_writeMSH.2.hdanc"):
        hou.hda.installFile(str(here / filename), oplibraries_file=None, force_use_assets=True)


if __name__ == "__main__":
    install()
    with tempfile.TemporaryDirectory(prefix="msh_preserve_") as tmp:
        exercise(Path(tmp))
