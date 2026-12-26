"""Native playback, exterior attribute parity and bounded work on a locked Read PVD."""

import base64
from collections import Counter
from contextlib import nullcontext, redirect_stdout
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import hou
import numpy as np

from test_readpvd_review_fixes_batch2 import (
    BASE, HEX, TET, module_hooks, new_reader, piece, write_pvd, write_vtu,
)


class Playback(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = BASE / "object_readPVD.1.0.hdanc"
        hou.hda.installFile(str(cls.library), oplibraries_file=None, force_use_assets=True)

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="playback α ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.files = [write_vtu(self.root / f"{k}.vtu", self.cell(TET, 10, k, 1))
                      for k in range(6)]
        self.pvd = write_pvd(self.root / "input.pvd", *self.files)
        self.n, self.m = new_reader("playback", self.pvd)
        self.addCleanup(self.n.destroy)
        self.assertEqual(Path(self.n.type().definition().libraryFilePath()), self.library)
        self.n.setParms({"color_attrib": "scalar", "smooth_field": 0,
                         "cache": 1, "update_playbar": 0, "topo_frame": 0})
        self.out = self.n.node("output")
        self.frame = self.n.node("frame_data")
        hou.playbar.setFrameRange(0, 240)
        hou.playbar.setPlaybackRange(1, 4)
        hou.setFrame(2)

    @staticmethod
    def cell(points, ctype, value, body):
        count = len(points)
        return piece(points, ctype, point_fields={
            "scalar": [value] * count, "body_ids": [body] * count,
            "solution": np.asarray(points) * (value * 0.05)},
            cell_fields={"region": [100 + value],
                         "direction": [[body, value, 0]]})

    def test_preload_hits_and_range(self):
        n = self.n
        self.assertEqual(self.out.geometry().pointFloatAttribValues("scalar"), (2,) * 4)
        before = (hou.frame(), hou.playbar.playbackRange(), n.evalParm("color_attrib"),
                  n.evalParm("color_max"), n.evalParm("PVD_file"))
        original = self.frame.cookCount()
        with redirect_stdout(io.StringIO()) as messages:
            n.parm("preload_playback").pressButton()
        self.assertIn("Prepared 4 playback steps", messages.getvalue())
        self.assertEqual(before, (hou.frame(), hou.playbar.playbackRange(),
                                  n.evalParm("color_attrib"), n.evalParm("color_max"),
                                  n.evalParm("PVD_file")))
        self.assertTrue(n.isLockedHDA())
        self.assertEqual(self.frame.cookCount(), original + 3)
        self.assertIn("4 frames cached", n.evalParm("cache_status"))
        for step in [4, 3, 1, 2]:
            hou.setFrame(step)
            self.assertEqual(self.out.geometry().pointFloatAttribValues("scalar"),
                             (step,) * 4)
        self.assertEqual(self.frame.cookCount(), original + 3)
        self.assertEqual(n.node("surface_template").cookCount(), 1)
        self.assertFalse(n.node("drop_interior_faces").cookCount())
        hou.setFrame(5)
        self.assertEqual(self.out.geometry().pointFloatAttribValues("scalar"), (5,) * 4)
        self.assertEqual(self.frame.cookCount(), original + 4)

    def test_small_rest_frame_does_not_inflate_cache_capacity(self):
        n, m = self.n, self.m
        # The rest frame of a large run often has more constant attributes
        # and occupies less memory than the steps on either side of a jump.
        fields = {"scalar": [1] * 4}
        fields.update({f"field{i}": [1, 2, 3, 4] for i in range(128)})
        write_vtu(self.files[1], piece(TET, point_fields=fields))
        cache = n.node("cache1")
        for step in (0, 1):
            hou.setFrame(step)
            self.assertIsNotNone(self.out.geometry())
            if step == 0:
                small = m._CACHE_FRAME_BYTES[n.sessionId()]
        large = m._CACHE_FRAME_BYTES[n.sessionId()]
        self.assertGreater(large, small * 1.5)
        n.parm("cache_memory_gb").set(2.2 * large / (1 << 30))
        for step in (2, 0, 3, 4, 1):
            hou.setFrame(step)
            self.assertIsNotNone(self.out.geometry())
            self.assertGreaterEqual(m._CACHE_FRAME_BYTES[n.sessionId()], large)
            self.assertLessEqual(cache.evalParm("maxframes"), 2)
            self.assertLessEqual(m._cache_contents(n, cache)[0], 2)
            self.assertIn("~2 fit", m.cache_status_text(n)[:30])
        n.parm("cache_memory_gb").set(0.5 * large / (1 << 30))
        self.assertTrue(m.cache_status_text(n).startswith("One frame exceeds"))
        n.parm("clear_cache").pressButton()
        self.assertNotIn(n.sessionId(), m._CACHE_FRAME_BYTES)

    def test_limit_cancel_stale_and_missing(self):
        m, n = self.m, self.n
        self.out.geometry()
        size = m._CACHE_FRAME_BYTES[n.sessionId()]
        n.parm("cache_memory_gb").set(size * 2.5 / (1 << 30))
        msg = m.preload_playback({"node": n})
        self.assertIn("Prepared 2", msg)
        self.assertIn("Cache limit", msg)
        count = self.frame.cookCount()
        with module_hooks(m, _system_memory=lambda: (8 << 30, 256 << 20)):
            self.assertIn("leave memory", m.preload_playback({"node": n}))
        self.assertEqual(count, self.frame.cookCount())
        n.parm("cache_memory_gb").set(1)
        progress = Mock()
        progress.updateLongProgress.side_effect = [None, hou.OperationInterrupted("cancel")]
        with module_hooks(m, _progress=lambda _: nullcontext(progress)):
            self.assertIn("Cancelled", m.preload_playback({"node": n}))
        before = self.files[1].stat()
        write_vtu(self.files[1], self.cell(TET, 10, 8, 1))
        os.utime(self.files[1], ns=(before.st_atime_ns, before.st_mtime_ns))
        with redirect_stdout(io.StringIO()) as messages:
            self.assertIsNone(m.preload_playback({"node": n}))
        self.assertIn("Refresh", messages.getvalue())
        m.refresh({"node": n})
        self.files[3].unlink()
        self.assertIn("step 3", m.preload_playback({"node": n}))
        self.assertEqual(hou.frame(), 2)
        n.parm("cache").set(0)
        with redirect_stdout(io.StringIO()) as messages:
            self.assertIsNone(m.preload_playback({"node": n}))
        self.assertIn("Cache Frames", messages.getvalue())

    def test_time_mapping_holds_and_skips(self):
        n, m = self.n, self.m
        n.setParms({"time_mapping": "time", "time_start_frame": 1,
                    "time_scale": hou.fps() / 3})
        self.assertEqual(list(m._playback_targets(n, (2, 9))), [(0, 1), (1, 4), (2, 7)])
        hou.playbar.setPlaybackRange(2, 9)
        self.assertIn("Prepared 3", m.preload_playback({"node": n}))
        self.assertEqual(hou.frame(), 2)
        before = self.frame.cookCount()
        for frame in (3, 4, 5, 8, 9):
            hou.setFrame(frame)
            self.assertEqual(self.out.geometry().pointFloatAttribValues("scalar")[0],
                             m.entry_index(n))
        self.assertEqual(self.frame.cookCount(), before)
        n.parm("time_scale").set(2 * hou.fps())
        self.assertEqual(list(m._playback_targets(n, (1, 4))), [(0, 1), (2, 2), (4, 3), (5, 4)])
        self.assertEqual(list(m._playback_targets(n, (5, 8))), [])

    def test_sparse_playback_and_refresh_visit_only_necessary_times(self):
        n, m = self.n, self.m
        # A long simulation squeezed into three whole frames. Creating the
        # timeline and computing its three target frames should be linear
        # in collection size, even when many steps have already been seen.
        times = [i / 25000 for i in range(50001)]
        clock = Mock(return_value=times)
        canonical = Mock(wraps=m._frame_for_step)
        mapping = Mock(return_value=(hou.frameToTime(1), hou.fps(), 0.0))
        recorded = {float(i): i for i in (1, 2, 3)}
        with module_hooks(m, _pvd_times=clock, time_mapping=mapping,
                          _frame_for_step=canonical,
                          _COOKED_FRAMES={n.sessionId(): recorded},
                          _frame_signature=lambda path, step: 1 + step // 25000):
            self.assertEqual(list(m._playback_targets(n, (1, 3))),
                             [(0, 1), (25000, 2), (50000, 3)])
            self.assertLessEqual(canonical.call_count, 5)
            clock.reset_mock()
            self.assertEqual(m.stale_cooked_frames(n), [])
            clock.assert_called_once_with(n)
            recorded[2.0] = -1
            self.assertEqual(m.stale_cooked_frames(n), [2.0])

    def test_exterior_has_identical_topology_and_data(self):
        n = self.n
        inverted = TET.copy()
        inverted[3, 2] *= -1
        inverted[[1, 2]] = inverted[[2, 1]]
        variants = ([(TET, 10, 1), (inverted, 10, 1)],
                    [(TET, 10, 1), (inverted, 10, 2), (HEX + 3, 12, 1),
                     (TET[:3] + 6, 5, 3)],
                    [(TET[:3], 5, 1)], [(TET[:2], 3, 2)])
        for which, cells in enumerate(variants):
            paths = [write_vtu(self.root / f"v{which}-{step}.vtu",
                               *(self.cell(points, typ, step + i, body)
                                 for i, (points, typ, body) in enumerate(cells)))
                     for step in (0, 1)]
            n.setParms({"PVD_file": str(write_pvd(self.root / f"v{which}.pvd", *paths)),
                        "visible_bodies": "", "remesh_mode": 0, "clip_mode": 0})
            for step in (0, 1, 0):
                hou.setFrame(step)
                n.parm("color_max").set(2 + step)
                self.assertIsNotNone(self.out.geometry(), self.out.errors())
                view = n.node("surface_view_switch")
                self.assertEqual(view.evalParm("input"), 1)
                actual = view.geometry()
                original = n.node("drop_interior_faces").geometry()
                self.assertEqual(self.snapshot(actual), self.snapshot(original))
                if which == 0:
                    self.assertEqual(actual.intrinsicValue("primitivecount"), 6)
                    self.assertEqual(actual.intrinsicValue("pointcount"), 8)
                for stage in ("surface_template", "surface_cells", "surface_details"):
                    self.assertFalse(n.node(stage).warnings(), (which, stage, n.node(stage).warnings()))
        for param in ("visible_bodies", "remesh_mode"):
            n.parm(param).set("2" if param == "visible_bodies" else 1)
            self.assertIsNotNone(self.out.geometry())
            self.assertEqual(n.node("surface_topology_switch").evalParm("input"), 1)
            n.parm(param).revertToDefaults()
        n.parm("clip_mode").set(1)
        self.assertIsNotNone(self.out.geometry())
        self.assertEqual(n.node("surface_view_switch").evalParm("input"), 0)

    @staticmethod
    def snapshot(geo):
        points = tuple(tuple(p.attribValue(a) for p in geo.points()) for a in geo.pointAttribs())
        prims = tuple((tuple(p.number() for p in prim.points()),
                       {a.name(): prim.attribValue(a) for a in geo.primAttribs()})
                      for prim in geo.prims())
        return (dict(zip((a.name() for a in geo.pointAttribs()), points)), prims,
                {a.name(): geo.attribValue(a) for a in geo.globalAttribs()})

    def test_center_cut_uses_uncut_selected_body_without_editing_animation(self):
        n = self.n
        mesh = write_vtu(self.root / "two.vtu", self.cell(TET, 10, 2, 1),
                         self.cell(TET + 20, 10, 4, 2))
        n.setParms({"PVD_file": str(write_pvd(self.root / "two.pvd", mesh)),
                    "visible_bodies": "2", "show_deformed": 1,
                    "clip_mode": 2, "clip_origin": (30, 40, 50),
                    "clip_direction": (0, 0, 1), "slice_thickness": 0.15})
        hou.setFrame(0)
        center = n.parm("center_clip")
        center.pressButton()
        np.testing.assert_allclose(n.evalParmTuple("clip_origin"), (24.6,) * 3, atol=1e-5)
        n.parm("show_deformed").set(0)
        center.pressButton()
        self.assertEqual(n.evalParmTuple("clip_origin"), (20.5,) * 3)
        self.assertEqual(n.evalParmTuple("clip_direction"), (0, 0, 1))
        self.assertAlmostEqual(n.evalParm("slice_thickness"), 0.15)
        self.assertEqual(n.evalParm("clip_mode"), 2)
        n.parm("clip_originx").setExpression("$F + 17")
        n.parm("visible_bodies").set("1")
        with redirect_stdout(io.StringIO()) as msg:
            center.pressButton()
        self.assertIn("animated", msg.getvalue())
        self.assertEqual(n.parm("clip_originx").expression(), "$F + 17")
        self.assertEqual(n.evalParmTuple("clip_origin"), (17, 20.5, 20.5))

    def test_viewport_overlay_fits_and_avoids_houdini_controls(self):
        code = self.n.type().definition().sections()["ViewerStateModule"].contents()
        scope = {}
        exec(compile(code, "ViewerStateModule", "exec"), scope)
        rect, probe = scope["_overlay_rect"], scope["_probe_anchor"]
        for corner in range(4):
            for w, h in [(1110, 753), (425, 268), (800, 340)]:
                x, y, width, height = rect(w, h, corner, 24, 28, 260)
                self.assertEqual(x, 24 if corner % 2 == 0 else w - 24 - width)
                self.assertGreaterEqual(y, 96 if corner % 2 == 0 else 40)
                self.assertLessEqual(y + height, h - (84 if corner % 2 == 0 else 56))
                self.assertEqual(width, 28)
                self.assertEqual(height, 260 if h == 753 else min(
                    260, h - (180 if corner % 2 == 0 else 96)))
                x, y, width, height = rect(w, h, corner, 1000, 500, 2000)
                self.assertTrue(0 <= x < x + width <= w)
                self.assertTrue(0 <= y < y + height <= h)
                self.assertTrue(x + width <= w / 2 if corner % 2 == 0 else x >= w / 2)
                x, y, width, height = rect(w, h, corner, 1000, 28, 2000)
                self.assertTrue(x + width <= w / 2 if corner % 2 == 0 else x >= w / 2)
                px, py, origin = probe(w, corner)
                if corner % 2 == 0:
                    self.assertEqual(origin, hou.drawableTextOrigin.BottomRight)
                    self.assertGreaterEqual(py, 40)
                else:
                    self.assertEqual(origin, hou.drawableTextOrigin.BottomLeft)
                    self.assertTrue(px >= 96 or py >= 96)

    def test_section_can_filter_whole_lines_by_displayed_vertex(self):
        fields = {"solution": np.tile([.25, 0., 0.], (8, 1))}
        for i, direction in enumerate(np.eye(3)):
            fields[f"F_{i + 1}"] = np.tile(direction, (8, 1))
            fields[f"cauchy_stress_{i + 1}"] = np.tile(direction * (i + 1), (8, 1))
            fields["fiber_direction_" + "xyz"[i]] = [float(i == 0)] * 8
        source = write_vtu(self.root / "vectors.vtu", piece(HEX, 12, fields))
        n, mod = new_reader("vectors", write_pvd(self.root / "vectors.pvd", source))
        self.addCleanup(n.destroy)
        mod.sync_available_options({"node": n})
        n.setParms({"show_deformed": 0, "smooth_field": 0,
                    "add_glyphs": 1, "glyph_tensor": "cauchy", "glyph_stride": 1,
                    "glyph_length_mode": "normalized", "tensor_scale": .4,
                    "show_fibers": 1, "fiber_frame": "reference",
                    "fiber_stride": 1, "fiber_scale": .4,
                    "clip_mode": 1, "clip_directionx": 2., "clip_directiony": 0.,
                    "clip_directionz": 0., "clip_originx": .5})

        def lines(expected):
            out = n.node("output")
            geo = out.geometry()
            self.assertIsNotNone(geo, out.errors())
            for group, count, sop in [("readpvd_glyphs", 3, "glyph_only"),
                                      ("readpvd_fibers", 1, "fiber_only")]:
                subset = geo.findPrimGroup(group)
                prims = subset.prims() if subset else ()
                self.assertEqual(len(prims), count * len(expected), group)
                self.assertEqual(n.node(sop).geometry().primCount(), len(prims), group)
                mids = []
                for prim in prims:
                    p, q = (pt.position() for pt in prim.points())
                    self.assertAlmostEqual((p - q).length(), .4, places=5)
                    mids.append(round((p[0] + q[0]) / 2, 5))
                self.assertEqual(sorted(mids), sorted(expected * count))

        both = [0., 1.] * 4
        self.assertFalse(n.evalParm("limit_vectors"))
        lines(both)
        reads = n.node("frame_data").cookCount()
        n.parm("limit_vectors").set(1)
        lines([1.] * 4)
        n.parm("clip_keep").set(1)
        lines([0.] * 4)
        n.setParms({"clip_mode": 2, "clip_originx": .94, "slice_thickness": .16})
        lines([1.] * 4)  # the length of the normal must not change the slab
        n.parm("clip_originx").set(.5)
        lines([])  # slab through the element interior contains no vertices
        n.setParms({"clip_originx": .25, "show_deformed": 1})
        lines([.25] * 4)
        n.parm("clip_mode").set(0)
        lines([.25, 1.25] * 4)
        self.assertEqual(n.node("frame_data").cookCount(), reads)
        self.assertTrue(n.isLockedHDA())

    def test_bulk_points_coincidence_and_face_matching(self):
        m = self.m
        rng = np.random.default_rng(247)
        points = rng.integers(-15, 16, size=(8234, 3)) * 0.001
        points[400:800] = points[:400] + 1e-12
        geo = hou.Geometry()
        m._create_mesh_points(geo, points)
        self.assertEqual(geo.intrinsicValue("primitivecount"), 0)
        np.testing.assert_array_equal(
            np.frombuffer(geo.pointFloatAttribValuesAsString("P"), np.float32),
            points.astype(np.float32).ravel())
        for body in (None, np.zeros(len(points)), rng.integers(1, 6, len(points))):
            keys = points.round(9)
            if body is not None:
                keys = np.column_stack([keys, body])
            _, reps, ids = np.unique(keys, axis=0, return_index=True, return_inverse=True)
            inverse, marked = m._coincidence_groups(points, body)
            np.testing.assert_array_equal(inverse, ids.ravel())
            np.testing.assert_array_equal(np.flatnonzero(marked), np.sort(reps))
            for family, width in (("tet", 4), ("hex", 8)):
                conn = rng.integers(0, len(points), size=(150, width))
                conn[50:57] = conn[:7]
                for offset in (0, 1 << 23):
                    ids = inverse + offset
                    order, faces = m._FACE_TABLES[family]
                    def key(indices):
                        return (tuple(sorted(ids[indices])),
                                body[indices[0]] if body is not None else 0)
                    rows = [[key(cell[order[f]]) for f in faces] for cell in conn]
                    counts = Counter(k for row in rows for k in row)
                    expected = [sum(1 << i for i, k in enumerate(row) if counts[k] > 1)
                                for row in rows]
                    np.testing.assert_array_equal(
                        m._interior_face_bits(conn, family, ids, body), expected)

    def test_streamed_limits_recheck_files_and_cancel_safely(self):
        n, m = self.n, self.m
        read = Mock(wraps=m._scan_frames)
        n.setParms({"range_lock": 0, "range_percentile": 0, "color_scale": 0})
        with module_hooks(m, _scan_frames=read):
            n.parm("autoscale_all").pressButton()
            self.assertEqual(n.evalParm("color_max"), 5)
            n.parm("color_max").set(70)
            n.parm("autoscale_all").pressButton()
            self.assertEqual(n.evalParm("color_max"), 5)
            self.assertEqual(read.call_count, 1)
            self.assertFalse(m._SCAN_CACHE)
            n.parm("color_scale").set(1)
            n.parm("autoscale_all").pressButton()
            self.assertEqual(n.evalParm("color_min"), 1)
            self.assertEqual(read.call_count, 2)
            original = self.files[5].stat()
            # Same PVD, filename, byte count and mtime. Replace only a VTU.
            data = self.files[5].read_bytes()
            self.assertIn(b"5.0 5.0 5.0 5.0", data)
            self.files[5].write_bytes(data.replace(b"5.0 5.0 5.0 5.0", b"8.0 8.0 8.0 8.0"))
            os.utime(self.files[5], ns=(original.st_atime_ns, original.st_mtime_ns))
            n.parm("autoscale_all").pressButton()
            self.assertEqual(n.evalParm("color_max"), 8)
            self.assertEqual(read.call_count, 3)
        n.setParms({"color_max": 25, "range_percentile": 1, "range_percentiles": (2, 98)})
        cancel = Mock()
        cancel.updateLongProgress.side_effect = [None, None, hou.OperationInterrupted("cancel")]
        with module_hooks(m, _progress=lambda _: nullcontext(cancel)):
            n.parm("autoscale_all").pressButton()
        self.assertEqual(n.evalParm("color_max"), 25)
        self.assertFalse(m._SCAN_CACHE)
        self.assertEqual(hou.frame(), 2)
        n.parm("autoscale_all").pressButton()
        self.assertEqual(n.evalParm("color_max"), 8)
        self.files[5].write_bytes(data)
        n.parm("autoscale_all").pressButton()
        self.assertEqual(n.evalParm("color_max"), 5)
        m.refresh({"node": n})
        self.assertFalse(m._EXTREMA_CACHE)

    def test_binary_headers_and_whitespace(self):
        for header in (b"abcd", b"abcdefgh", b"abcdef"):
            for data in (b"a", b"bc", b"xyz", b"1" * 701):
                for coded in (base64.b64encode(header + data),
                              base64.b64encode(header) + base64.b64encode(data)):
                    spaced = b"\t \n".join(bytes([value]) for value in coded)
                    self.assertEqual(self.m._Reader._decode_inline_base64(spaced),
                                     header + data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
