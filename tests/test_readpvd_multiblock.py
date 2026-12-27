"""Exercise overlapping VTM layers on the built reader. Run with hython."""
import json
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import hou
import numpy as np

from test_readpvd_review_fixes_batch2 import TET, piece, write_pvd, write_vtu
from test_readpvd_review_fixes_r2 import bundle


def scene(root):
    steps = []
    for i in range(3):
        def fields(count, body):
            return {"solution": np.tile([0.125 * i, 0., 0.], (count, 1)),
                    "body_ids": [body] * count}

        vol = write_vtu(root / f"v{i}.vtu", *(
            piece(TET + [2 * j, 0, 0], 10,
                  dict(fields(4, j + 1), surface_value=np.tile([1, 2, 3], (4, 1))))
            for j in range(2)))
        surf = write_vtu(root / f"s{i}.vtu", *(
            piece(TET[:3] + [2 * j, 0, 0], 5,
                  dict(fields(3, j + 1), value=[-1, 42 + i, 1 + j]))
            for j in range(2)))
        contact = write_vtu(root / f"c{i}.vtu", piece(
            TET[:3], 5, dict(fields(3, 1), force=[[0, 3, 4], [0, 0, 0], [1, 0, 0]])))
        pts = write_vtu(root / f"p{i}.vtu", piece(TET[:1], 1, fields(1, 1)))
        steps.append(bundle(root / f"{i}.vtm", Volume=vol, Surface=surf,
                            Contact=contact, Points=pts))
    write_pvd(root / "test.pvd", *steps)
    # Use the same valid primary and siblings at the damaged / missing steps.
    bad = root / "broken.vtu"
    bad.write_text("<VTKFile><UnstructuredGrid>")
    untagged = write_vtu(root / "untagged.vtu", piece(
        TET[:3], 5, {"solution": [-2., 0., 1.]}))
    nan = write_vtu(root / "nan.vtu", piece(
        TET[:3], 5, {"solution": [[np.nan, 0, 0]] * 3}))
    broken_hdf = root / "broken.hdf"
    broken_hdf.write_bytes(b"incomplete")
    for label, file in (("damaged", bad), ("bad_hdf", broken_hdf), ("gap", None),
                        ("scalar", untagged), ("nan", nan)):
        path = bundle(root / f"{label}.vtm", Volume=vol, Contact=contact,
                      Points=pts, **({"Surface": file} if file else {}))
        write_pvd(root / f"{label}.pvd", steps[0], path, steps[2])


def reader(root, name="test"):
    hou.setFrame(0)
    n = hou.node("/obj").createNode("readPVD::1.0", exact_type_name=True)
    n.setParms({"PVD_file": str(root / f"{name}.pvd"), "time_mapping": "steps",
                "update_playbar": 0, "legend_mode": 0, "surface_only": 1})
    n.parm("PVD_file").pressButton()
    n.setParms({"multi_surface_field": "value", "multi_contact_field": "force",
                "show_deformed": 1, "multi_volume_show": 1,
                "multi_surface_show": 1, "multi_contact_show": 1,
                "multi_points_show": 1})
    n.parmTuple("multi_surface_range").set((-1., 2.))
    return n, n.hdaModule()


def display(n):
    g = n.node("output").geometry()
    errors = {s.name(): s.errors() for s in n.children() if s.errors()}
    assert g is not None and not errors, errors
    assert n.isLockedHDA()
    return g


def samples(n):
    return n.node("multi_block_display").geometry()


def names(g):
    return set(g.pointStringAttribValues("pvd_block")) if g.findPointAttrib("pvd_block") else set()


def points(g, slug):
    group = g.findPointGroup("readpvd_block_" + slug)
    return group.points() if group else ()


def check_primary(before, after):
    # Primary geometry always comes first, including caps and clipped points.
    for attrib in before.pointAttribs():
        if attrib.dataType() == hou.attribData.String:
            continue
        assert after.findPointAttrib(attrib.name()).size() == attrib.size()
        kind = "Int" if attrib.dataType() == hou.attribData.Int else "Float"
        getter = f"point{kind}AttribValuesAsString"
        original = getattr(before, getter)(attrib.name())
        assert getattr(after, getter)(attrib.name()).startswith(original), attrib.name()
    for p in before.prims():
        q = after.prim(p.number())
        assert [v.number() for v in p.points()] == [v.number() for v in q.points()]
        if after.findPrimAttrib("pvd_block"):
            assert not q.attribValue("pvd_block")
    assert after.findPrimAttrib("Cd") is None


def test_primary(root):
    n, m = reader(root)
    orig = display(n).freeze()
    assert orig.primCount() == 8 and n.node("multi_block_display").cookCount() == 0
    n.setParms({"show_multi_blocks": 1})
    g = display(n)
    assert not any(s.warnings() for s in n.children())
    check_primary(orig, g)
    assert names(g) == {"", "Surface", "Contact", "Points"}
    assert not points(g, "volume")
    assert g.findPointGroup("readpvd_block_volume") is None
    assert g.findPrimGroup("readpvd_block_volume") is None
    n.setParms({"multi_contact_show": 0, "multi_surface_show": 0})
    one = display(n)
    check_primary(orig, one)
    for groups in (one.pointGroups(), one.primGroups()):
        assert {group.name() for group in groups if group.name().startswith("readpvd_block_")} == {
            "readpvd_block_points"}
    n.setParms({"multi_contact_show": 1, "multi_surface_show": 1})
    g = display(n)
    assert g.findPointAttrib("surface_value").size() == 3
    assert g.findPointAttrib("readpvd_surface_value").size() == 1
    # None of the coincident input faces survive as another shaded sheet.
    def key(face):
        return tuple(sorted(tuple(point.position()) for point in face.points()))
    keys = [key(face) for face in g.prims()]
    assert len(keys) == len(set(keys))
    for slug in ("surface", "contact", "points"):
        group = g.findPrimGroup("readpvd_block_" + slug)
        assert group and group.prims()
        assert all(p.attribValue("pvd_block") == slug.title() for p in group.prims())
        marker = points(g, slug)[0]
        assert m.probe_pick(n, marker.number()) == "" and n.evalParm("probe_point") == -1
    assert "PVD Block: Volume" in m.probe_pick(n, 0)
    assert m.legend_title_text(n).startswith("Volume - ")
    n.parm("legend_title").set("Stress")
    assert m.legend_title_text(n) == "Volume - Stress"
    n.setParms({"legend_mode": 3, "gnomon_show": 1})
    combined = display(n)
    assert not any(s.warnings() for s in n.children())
    for role in ("legend", "gnomon", "block_surface", "block_points", "block_contact"):
        group = combined.findPrimGroup("readpvd_" + role)
        assert group.primCount()
        assert m.probe_pick(n, group.prims()[0].points()[0].number()) == ""
        assert n.evalParm("probe_point") == 0
    assert combined.findPrimAttrib("Cd") is None
    assert n.node("legend_bar").geometry().attribValue("legend_title") == "Volume - Stress"
    n.setParms({"legend_mode": 0, "gnomon_show": 0, "show_multi_blocks": 0})
    assert m.legend_title_text(n) == "Stress"
    check_primary(orig, display(n))
    assert not names(display(n))
    n.parm("show_multi_blocks").set(1)
    for name in ("Surface", "Contact", "Points", "Volume"):
        n.parm("source_block").set(name)
        n.parm("source_block").pressButton()
        n.updateParmStates()
        assert n.parm(f"multi_{name.lower()}_show").isDisabled()
        assert n.evalParm("probe_point") == -1
        assert name not in names(display(n))
        assert names(samples(n)) == {"Volume", "Surface", "Contact", "Points"} - {name}
    n.destroy()


def test_filtering(root):
    n, m = reader(root)
    n.parm("show_multi_blocks").set(1)
    for ids, present in (("1", {"Surface", "Points", "Contact"}),
                         ("2", {"Surface"}), ("999", set())):
        n.parm("visible_bodies").set(ids)
        output = display(n)
        assert names(samples(n)) == present
        assert len(points(samples(n), "surface")) == (3 if present else 0)
        if not present:
            assert output.pointCount() == 0
    n.setParms({"visible_bodies": "", "clip_mode": 1, "clip_fill": 1})
    n.parmTuple("clip_direction").set((3., 0., 0.))
    n.parmTuple("clip_origin").set((0.5, 0., 0.))
    for mode, side, xs in ((1, "above", [1, 2, 3, 2]), (1, "below", [0, 0]),
                           (2, "above", [0, 1, 0])):
        n.setParms({"show_multi_blocks": 0, "clip_mode": mode, "clip_keep": side,
                    "slice_thickness": 1.1})
        primary = display(n).freeze()
        n.parm("show_multi_blocks").set(1)
        check_primary(primary, display(n))
        assert [p.position()[0] for p in points(samples(n), "surface")] == xs
    n.setParms({"clip_mode": 0, "multi_marker_limit": 2})
    hou.setFrame(2)
    display(n)
    anchors = points(samples(n), "surface")
    # One sample per visible body, first eligible row with a budget of one.
    assert [p.attribValue("readpvd_block_row") for p in anchors] == [0, 3]
    np.testing.assert_equal([p.position()[0] for p in anchors], [.25, 2.25])
    assert "2/6" in n.evalParm("multi_block_status")
    main = (n.evalParm("color_min"), n.evalParm("color_max"))
    n.parm("multi_surface_fit").pressButton()
    # The extremum at the second row did not receive a marker.
    assert n.evalParmTuple("multi_surface_range") == (-1., 44.)
    assert main == (n.evalParm("color_min"), n.evalParm("color_max"))
    n.parm("multi_contact_fit").pressButton()
    assert n.evalParmTuple("multi_contact_range") == (0., 5.)
    n.parm("multi_contact_reduction").set("y")
    n.parm("multi_contact_fit").pressButton()
    assert n.evalParmTuple("multi_contact_range") == (0., 3.)
    n.setParms({"show_deformed": 0, "multi_marker_limit": 0})
    display(n)
    assert len(points(samples(n), "surface")) == 6
    assert points(samples(n), "surface")[0].position()[0] == 0.
    # A million dense points should not suppress a separate coarse part.
    ids = np.zeros(1000000)
    ids[[7, 18, 35]] = 17
    mesh = {"point_data": {"body_ids": ids},
            "points": np.broadcast_to([0., 0., 0.], (len(ids), 3))}
    chosen = m._balanced_rows(mesh, None, len(ids), 50)
    assert len(chosen) == len(np.unique(chosen)) == 50
    assert np.count_nonzero(ids[chosen] == 17) == 3
    assert (np.diff(chosen) > 0).all()
    limited = m._balanced_rows(mesh, None, len(ids), 2)
    assert sorted(ids[limited]) == [0, 17]
    n.destroy()


def test_recovery(root):
    for label in ("gap", "damaged", "bad_hdf", "nan", "scalar"):
        n, m = reader(root, label)
        n.parm("show_multi_blocks").set(1)
        display(n)
        hou.setFrame(1)
        if label in ("scalar", "nan"):
            n.parm("multi_surface_field").set("solution")
        assert "Volume" in m.source_block_menu({"node": n})[::2]
        assert "solution" in m._frame_metadata(n)["Volume"]
        assert len(display(n).prims()) >= 8
        assert {"Contact", "Points"} <= names(samples(n))
        if label == "scalar":
            assert "Scalar Solution" in n.parm("multi_surface_field").menuLabels()
            n.parmTuple("multi_surface_range").set((-2., 1.))
            colors = points(samples(n), "surface")
            np.testing.assert_array_equal([p.position() for p in colors], TET[:3])
            np.testing.assert_allclose(colors[0].attribValue("Cd"), (0, 0, 0))
            np.testing.assert_allclose(colors[-1].attribValue("Cd"), (1, 1, 1))
            n.parm("visible_bodies").set("1")
            display(n)
            assert "no body IDs" in n.evalParm("multi_block_status")
            n.parm("visible_bodies").set("")
        else:
            assert "Surface" not in names(samples(n))
            assert "Surface skipped" in n.evalParm("multi_block_status")
            assert n.node("multi_block_display").warnings()
            if label == "nan":
                n.parm("show_deformed").set(0)
                display(n)
                bad = points(samples(n), "surface")[0]
                np.testing.assert_allclose(bad.attribValue("Cd"), n.evalParmTuple("invalid_color"))
            if label == "gap":
                assert not n.evalParm("has_block_surface")
        n.parm("multi_surface_field").set("value")
        hou.setFrame(2)
        assert n.evalParm("has_block_surface") and n.evalParm("multi_surface_show")
        assert "Surface" in names(display(n))
        assert not n.node("multi_block_display").warnings()
        n.parm("multi_surface_field").set("absent")
        assert "Surface" not in names(display(n))
        assert "missing field" in n.evalParm("multi_block_status")
        n.destroy()


def test_unassigned_sides(root):
    # PolyFEM writes INT_MAX for faces outside any selected boundary.
    surf = write_vtu(root / "sides.vtu",
                     piece(TET[:3], 5, {"sidesets": [2, 7, 2147483647]}),
                     piece(TET[:3], 5, {"sidesets": [7, 2, 2147483647]}))
    write_pvd(root / "sides.pvd",
              bundle(root / "sides.vtm", Volume=root / "v0.vtu", Surface=surf))
    n, m = reader(root, "sides")
    n.setParms({"multi_surface_field": "sidesets", "multi_points_show": 0,
                "multi_contact_show": 0, "multi_volume_show": 0, "show_multi_blocks": 1})
    n.parm("multi_surface_fit").pressButton()
    assert n.evalParmTuple("multi_surface_range") == (2., 7.)
    display(n)
    anchors = points(samples(n), "surface")
    assert [p.attribValue("readpvd_surface_sidesets") for p in anchors] == [2., 7.]
    assert "2/4" in n.evalParm("multi_block_status")
    n.parm("source_block").set("Surface")
    n.parm("source_block").pressButton()
    n.setParms({"color_attrib": "sidesets", "smooth_field": 1})
    n.parm("color_attrib").pressButton()
    g = display(n)
    assert g.point(2).attribValue("sidesets") == 2147483648.
    assert g.point(0).attribValue("for_color") == 2.
    assert g.point(3).attribValue("for_color") == 7.
    np.testing.assert_allclose(g.point(2).attribValue("Cd"), n.evalParmTuple("missing_color"))
    assert "Unassigned" in m.probe_readout(n, 2)[1]
    for fit in (m.autoscale, m.autoscale_all):
        fit({"node": n})
        assert (n.evalParm("color_min"), n.evalParm("color_max")) == (2., 7.)
    n.destroy()


def test_fibers_and_glyphs(root):
    fields = {"solution": np.zeros((4, 3))}
    for axis, label in enumerate("xyz"):
        fields[f"F_{axis + 1}"] = np.tile(np.eye(3)[axis] * (1 + .2 * axis), (4, 1))
        fields[f"fiber_direction_{label}"] = np.full(4, float(axis == 0))
    vol = write_vtu(root / "fibers.vtu", piece(TET, 10, fields))
    step = bundle(root / "fibers.vtm", Volume=vol, Surface=root / "s0.vtu")
    write_pvd(root / "fibers.pvd", step)
    n, m = reader(root, "fibers")
    # s0 extends to x=3. A cut at the scene midpoint x=1.5 would
    # incorrectly hide this entire volume, even with the overlay off.
    assert n.evalParmTuple("clip_origin") == (.5, .5, .5)
    n.parmTuple("clip_direction").set((1., 2., .25))
    n.parmTuple("clip_origin").set((.7, .3, .1))
    n.setParms({"add_glyphs": 1, "glyph_stride": 1, "show_fibers": 1,
                "multi_points_show": 0, "multi_contact_show": 0,
                "fiber_stride": 1, "glyph_tensor": "right_cauchy_green",
                "smooth_field": 0, "derived": 1, "limit_vectors": 1,
                "slice_thickness": 1.35})
    m.sync_available_options({"node": n})
    m.autoglyph({"node": n})
    m.autofiber({"node": n})
    for mode in (0, 1, 2):
        n.parm("clip_mode").set(mode)
        for show in (0, 1):
            n.parm("show_multi_blocks").set(show)
            g = display(n)
            warnings = {s.name(): s.warnings() for s in n.children() if s.warnings()}
            assert not warnings, (mode, show, warnings)
            assert bool(points(g, "surface")) == bool(show)
            assert g.findPrimAttrib("Cd") is None
            data = []
            for group in ("readpvd_glyphs", "readpvd_fibers"):
                lines = g.findPrimGroup(group)
                assert lines and lines.primCount()
                assert m.probe_pick(n, lines.prims()[0].points()[0].number()) == ""
                assert n.evalParm("probe_point") == -1
                data.append([(tuple(p.position()), p.attribValue("Cd"))
                             for line in lines.prims() for p in line.points()])
            if show:
                assert data == original
            else:
                original = data
    n.parmTuple("clip_origin").set((0., 0., 0.))
    n.parm("clip_originx").setExpression("$F")
    m._autocenter_clip(n)
    assert n.parm("clip_originx").expression() == "$F"
    assert n.evalParmTuple("clip_origin") == (0., 0., 0.)
    n.destroy()


def test_layer_keys(root):
    n, m = reader(root)
    scope = {}
    code = n.type().definition().sections()["ViewerStateModule"].contents()
    exec(compile(code, "ViewerStateModule", "exec"), scope)
    for corner in range(4):
        for w, h in ((1110, 753), (523, 443), (425, 268)):
            rect = scope["_overlay_rect"](w, h, corner, 24, 28, 260)
            rows = scope["_layer_key_rects"](w, h, corner, rect, 3)
            assert len(rows) == (3 if w == 1110 else 0)
            for x, y, width, room in rows:
                assert 0 <= x < x + width <= w and 0 < y < y + 26 < h
                assert x >= w / 2 if corner % 2 else x + width <= w / 2
                assert y + 26 < rect[1] or y >= rect[1] + rect[3] + 30
    # A collapsed range maps every finite value to the ramp midpoint.
    # Both legends and marker keys must show that same single color.
    n.setParms({"show_multi_blocks": 1, "legend_mode": 3, "color_min": .25,
                "color_max": .25, "legend_ticks": 5, "range_lock": 1})
    n.parmTuple("multi_surface_range").set((1., 1.))
    display(n)
    assert list(m.legend_values(n)) == [.25]
    rect = (20, 50, 28, 260)
    def check_color(g, parm, count=None):
        cd = np.asarray(g.pointFloatAttribValues("Cd")).reshape(-1, 3)[:count]
        expected = n.parm(parm).evalAsRamp().lookup(.5)
        assert len(cd) and np.allclose(cd, expected)

    check_color(scope["_bar_geometry"](n, *rect), "color_ramp")
    check_color(n.node("legend_bar").geometry(), "color_ramp", 48 * 4)
    check_color(scope["_layer_bars"]([(20, 40, 110, 250)],
                [n.parm("multi_surface_ramp").evalAsRamp()], [True]), "multi_surface_ramp")
    keys = json.loads(samples(n).attribValue("readpvd_layer_keys"))
    assert [key[3] for key in keys if key[0] == "Surface"] == [True]
    assert all(np.allclose(p.attribValue("Cd"), n.parm("multi_surface_ramp").evalAsRamp().lookup(.5))
               for p in points(samples(n), "surface"))
    ticks = scope["_tick_geometry"](n, *rect)
    assert ticks.primCount() == 1 and ticks.point(0).position()[1] == 180
    signature = scope["_bar_cache_key"](n, *rect)
    n.parm("color_max").set(1.)
    assert scope["_bar_cache_key"](n, *rect) != signature
    assert scope["_tick_geometry"](n, *rect).primCount() == 5
    n.destroy()


def test_invalidation(root):
    n, m = reader(root)
    n.setParms({"show_multi_blocks": 1, "cache": 1})
    display(n)
    namespace = m._overlay_data.__globals__
    cache = namespace["_OVERLAY_SAMPLE_CACHE"]
    assert cache and all(len(a) <= 4096 for a, *_ in cache.values())
    def unexpected_read(*args):
        raise AssertionError("overlay ramp edit reread mesh")

    with patch.dict(namespace, read_mesh_cached=unexpected_read):
        n.parmTuple("multi_surface_range").set((-1., 1.))
        display(n)
    old = root / "s0.vtu"
    original = old.stat()
    replacement = root / "new.vtu"
    replacement.write_bytes(old.read_bytes().replace(b"42.0", b"84.0"))
    assert replacement.stat().st_size == original.st_size
    os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
    os.replace(replacement, old)
    m.refresh({"node": n})
    display(n)
    assert points(samples(n), "surface")[1].attribValue("readpvd_surface_value") == 84.
    m.clear_cache({"node": n})
    assert not any(key[0] == n.evalParm("PVD_file") for key in cache)
    n.destroy()


if __name__ == "__main__":
    asset = Path(__file__).resolve().parents[1] / "object_readPVD.1.0.hdanc"
    hou.hda.installFile(str(asset), oplibraries_file=None, force_use_assets=True)
    with tempfile.TemporaryDirectory(prefix="readpvd_layers_") as tmp:
        root = Path(tmp)
        scene(root)
        for test in (test_primary, test_filtering, test_recovery, test_unassigned_sides,
                     test_fibers_and_glyphs, test_layer_keys, test_invalidation):
            test(root)
            print("PASS", test.__name__, flush=True)
    print("ALL PASS")
