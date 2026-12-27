"""Named reactions after a standalone checkpoint, relocation and file replacement."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
from unittest.mock import patch

import hou
import numpy as np

from test_export_data import export, set_quantity, set_region, table
from test_model_oracle_pipeline import READ_PVD, exact_definition, read_json
from test_residual_mechanics import expected_states, pressure_fixture
from test_simulation_oracle_pipeline import pipeline_inputs, run_reader
from test_transient_load_restart import new_node, SPLIT, TIMES

PVD = "pressure-check.pvd"
SUPPORT = "Lower support"
ACTIONS = ("force_show_chart", "force_compute", "force_open_csv")


def expected():
    # Sum support inertia (M_base,apex = 3 kg in total), elastic shear,
    # and actual follower pressure at two of the three loaded nodes.
    return np.array([5 * a - 36 * t for t, (_, a) in zip(TIMES, expected_states())])


def choose(reader):
    reader.setParms({"force_sets": "1", "force_chart_set": "1", "force_chart_quantity": 0,
                     "force_chart_component": 0, "force_chart_against": 1})


def check(reader, first, workbook=False):
    choose(reader)
    m = reader.hdaModule()
    file = reader.evalParm("PVD_file")
    binding = m._measurement_binding(file)
    assert binding and "error" not in binding and binding["first"] == first, binding
    if reader.parm("time_mapping").evalAsString() == "steps":
        assert m.playbar_range(reader)[0] == first
    reader.parm("time_mapping").set("auto")
    assert m.time_mapping(reader) == (0., 1., 0.)
    assert m.playbar_range(reader)[0] == m.entry_frame(reader, first)
    hou.setFrame(m.entry_frame(reader, first))
    assert SUPPORT in m.force_readout_text(reader), m.force_readout_text(reader)
    data = reader.node("OUT_result")
    data.cook(force=True)
    assert data.geometry().intrinsicValue("pointcount") == 4, data.errors()
    series = m.show_force_chart({"node": reader})
    assert series and series[2:4] == ("time", "reaction x") and SUPPORT in series[4]
    np.testing.assert_array_equal(series[0], TIMES)
    values = series[1]
    assert np.isnan(values[:first]).all()
    np.testing.assert_allclose(values[first:], expected()[first:], atol=1e-8, rtol=1e-8)
    reader.parm("force_compute").pressButton()
    memo = m._FORCE_CURVES[reader.sessionId()]
    assert memo["nodes"] == {1: 3} and memo["unmatched"] == {1: 0}
    assert m._chart_inputs_current(reader, start=1000, marker=first)
    caption = m._chart_display(reader, series)
    assert caption[2:4] == ("time (s)", "reaction x (N)"), caption[2:4]
    assert [x.tolist() for x in m._chart_segments(np.isfinite([np.nan, 1, 2, np.nan, 3]))] == [[1, 2], [4]]
    path = Path(m.force_csv_path(reader))
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    np.testing.assert_array_equal([float(row[series[4] + ": reaction x"]) for row in rows], values)
    if first:
        hou.setFrame(m.entry_frame(reader, first - 1))
        assert "Before this restart" in m.force_readout_text(reader)
        hou.setFrame(m.entry_frame(reader, first))
    if workbook:
        reader.setParms({"export_regions": 1, "export_quantities": 1, "export_forces": 1,
                         "export_force_sets": "1", "export_units": 1, "export_per_item": 0,
                         "export_force_reaction": 1, "export_force_x": 1})
        set_region(reader, 1, "all", "Solid")
        set_quantity(reader, 1, "_volume")
        _, sheets = export(reader)
        columns = table(sheets["Data"])
        reaction = columns[f"Sideset 1 [{SUPPORT}]: reaction x"]
        assert reaction[:first] == [None] * first
        np.testing.assert_allclose(reaction[first:], values[first:], atol=1e-8, rtol=1e-8)
    return [float(v) if np.isfinite(v) else None for v in values]


def refuse(reader, workbook=False):
    m = reader.hdaModule()
    path = Path(m.force_csv_path(reader))
    path.write_text("Previously exported reactions")
    with patch.object(m.subprocess, "Popen") as launch, patch.object(os, "startfile", create=True) as native:
        for button in ACTIONS:
            reader.parm(button).pressButton()
            assert reader.sessionId() not in m._FORCE_CURVES
            assert path.read_text() == "Previously exported reactions"
        launch.assert_not_called()
        native.assert_not_called()
    if workbook:
        try:
            m.export_data(reader)
        except m.ExportError:
            pass
        else:
            raise AssertionError("An altered result reached the measured workbook")


def source(work, binary, identity, hdf, half=False, portable=True, skip=1):
    node, _ = pressure_fixture(work, binary)
    assert node.evalParm("checkpoint_measurements") == 0
    node.setParms({"checkpoint_measurements": int(portable), "use_hdf5": int(hdf), "skip_frame": skip,
                   "paraview_file_name": PVD, "sideset_label1_1_1": SUPPORT,
                   "value_1_1_3_1": json.dumps("-36*t" if half else "-72*t")})
    reader = run_reader(node, work, binary, identity)
    written = work / "input/hda_measurements.json"
    params = read_json(work / "input/params.json")
    if portable:
        assert set(read_json(written)) == {"schema", "version", "timeline", "force_sets"}
        assert hashlib.sha256(written.read_bytes()).hexdigest() == \
            params["provenance"]["houdini_measurements_sha256"]
    else:
        assert not written.exists() and "houdini_measurements_sha256" not in params["provenance"]
    return reader


def resume(work, binary, identity, checkpoint):
    resumed = new_node(work, binary)
    resumed.setParms({"num_geos": 0, "resume_checkpoint": str(checkpoint),
                      "paraview_file_name": "incorrect.pvd"})
    module = resumed.hdaModule()
    run = module.run_background({"node": resumed})
    assert run and run["popen"].wait(timeout=60) == 0, run
    manifest = read_json(work / "output/run-manifest.json")
    assert manifest["build"] == identity["build_info"]
    exe = manifest["process"]["executable"]
    assert Path(exe["path"]).resolve() == binary and exe["sha256"] == identity["solver_sha256"]
    resumed.parm("open_results").pressButton()
    reader = hou.node(resumed.userData(module._RESULTS_NODE))
    assert Path(reader.evalParm("PVD_file")).name == PVD
    assert resumed.evalParm("paraview_file_name") == "incorrect.pvd"
    return reader


def portable_case(root, binary, identity, hdf):
    work = root / ("hdf" if hdf else "vtu")
    work.mkdir()
    original, resumed, half = work / "original", work / "split", work / "half"
    reader = source(original, binary, identity, hdf)
    check(reader, 0)
    restored = new_node(work / "imported", binary)
    restored.parm("old_input_dir").set(str(original / "input"))
    restored.hdaModule().read_params({"node": restored})
    assert restored.evalParm("checkpoint_measurements") == 1
    checkpoint = work / "detached.hdf5"
    shutil.copy2(original / f"output/checkpoint_{SPLIT}.hdf5", checkpoint)
    original.rename(work / "moved-original")
    reader = resume(resumed, binary, identity, checkpoint)
    check(reader, SPLIT)
    archive = work / "only the results"
    (resumed / "output").rename(archive)
    checkpoint.rename(work / "moved.hdf5")
    # No input folder or original checkpoint is needed at the new location.
    output = archive / PVD
    reader = hou.node("/obj").createNode("readPVD::1.0", "relocated")
    exact_definition(reader, READ_PVD)
    reader.parm("PVD_file").set(str(output))
    verified = check(reader, SPLIT, True)
    m = reader.hdaModule()
    source(half, binary, identity, hdf, half=True)
    receipt = read_json(archive / "houdini-readback.json")
    pair = receipt["frames"][str(SPLIT)]
    # The two files are readable results from different simulations on the
    # same geometry. Restore their mtimes too, without clearing the reader.
    for name in (pair["volume"]["file"], pair["vtm"]["file"], PVD, "houdini-readback.json"):
        target = archive / name
        original_bytes, stat = target.read_bytes(), target.stat()
        replacement = (half / "output" / name).read_bytes()
        if replacement == original_bytes:
            replacement += b"\n"
        target.write_bytes(replacement)
        os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert not m._chart_inputs_current(reader, start=1, marker=SPLIT)
        if name == pair["volume"]["file"]:
            raw = m.load_frame(str(output), SPLIT, blocks=("Volume",))["Volume"]
            assert len(raw["points"]) == 4
        refuse(reader, workbook=True)
        target.write_bytes(original_bytes)
        os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert check(reader, SPLIT) == verified
    sibling = archive / "stale.pvd"
    shutil.copy2(output, sibling)
    reader.parm("PVD_file").set(str(sibling))
    refuse(reader)
    reader.parm("PVD_file").set(str(output))
    assert check(reader, SPLIT) == verified
    # Legitimate earlier results in a reused directory are outside this run.
    old = work / "moved-original/output"
    for step in range(SPLIT):
        for path in old.glob(f"step_{step}.*"):
            shutil.copy2(path, archive / path.name)
    assert check(reader, SPLIT, True) == verified
    later = resume(work / "next", binary, identity, archive / f"checkpoint_{SPLIT + 1}.hdf5")
    check(later, SPLIT + 1)
    (work / "reactions.json").write_text(json.dumps(verified, allow_nan=False) + "\n")
    print("PASS", work.name, "checkpoint, relocation, second restart, stale names and frame recovery", verified)


def spaced_outputs(root, binary, identity):
    for skip in (2, 3):
        work = root / f"every_{skip}"
        work.mkdir()
        original = work / "initial"
        reader = source(original, binary, identity, True, skip=skip)
        for first in (0, SPLIT):
            if first:
                reader = resume(work / "continued", binary, identity,
                                original / f"output/checkpoint_{first}.hdf5")
            choose(reader)
            m = reader.hdaModule()
            binding = m._measurement_binding(reader.evalParm("PVD_file"))
            assert binding and "error" not in binding, binding
            index = (first + skip - 1) // skip
            assert binding["first"] == index
            series = m.show_force_chart({"node": reader})
            assert series and np.isnan(series[1][:index]).all()
            np.testing.assert_allclose(series[0], TIMES[::skip], atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(series[1][index:], expected()[::skip][index:], atol=1e-8, rtol=1e-8)
        print("PASS every", skip, "output steps including continuation from step", SPLIT)


if __name__ == "__main__":
    root, binary, identity = pipeline_inputs(__doc__)
    for hdf in (False, True):
        portable_case(root, binary, identity, hdf)
    original = root / "legacy"
    source(original, binary, identity, False, portable=False)
    work = root / "legacy-resumed"
    reader = resume(work, binary, identity, original / f"output/checkpoint_{SPLIT}.hdf5")
    shutil.copy2(original / "input/hda_scene.json", work / "input/hda_scene.json")
    refuse(reader)
    assert reader.hdaModule().scene_record(reader) is None
    # Older manifests sometimes remain in a reused folder. The actual input
    # still declares a standalone continuation and does not own these names.
    shutil.copy2(original / "output/run-manifest.json", work / "output/run-manifest.json")
    refuse(reader)
    assert reader.hdaModule().scene_record(reader) is None
    print("PASS unbound standalone continuation with no invented measurements")
    spaced_outputs(root, binary, identity)
