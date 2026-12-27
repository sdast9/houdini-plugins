"""Probe and Clip / Slice tab parameter templates."""

import hou

from .helpers import READ_ONLY, _callback, _menu_script


def build_probe_tab():
    probe = hou.FolderParmTemplate("probe_folder", "Probe",
                                   folder_type=hou.folderType.Tabs)
    probe.addParmTemplate(hou.ToggleParmTemplate(
        "probe_enabled", "Enable Viewport Probe", default_value=False,
        script_callback="hou.phm().overlay_feature_changed(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="Click the displayed result to inspect position, selected field, "
             "vector/tensor values, IDs, and reference comparison. Enabling "
             "this activates the node's viewer state (no need to press Enter "
             "in the viewport); the probe works while that state is active."))
    probe_pt = hou.IntParmTemplate(
        "probe_point", "Probed Point Number", 1, default_value=(-1,), min=-1,
        help="The last probed vertex (-1 = none): its point number in the "
             "result before clipping (the point number in the loaded block's "
             "result file). The marker follows this vertex as frames change, "
             "also while a clip or slice is active; you can also type a "
             "number to probe it directly.")
    probe_pt.setConditional(
        hou.parmCondType.DisableWhen, "{ probe_enabled == 0 }")
    probe.addParmTemplate(probe_pt)
    probe_readout = hou.StringParmTemplate(
        "probe_readout", "Probe Readout", 1,
        default_value=("Enable the viewport probe and click the result.",),
        tags={"editor": "1", "editorlines": "4-10"},
        help="Read-only text with the probed point's position, displacement, "
             "field value, body and sideset ids, principal values and "
             "reference comparison.")
    probe_readout.setConditional(hou.parmCondType.DisableWhen, READ_ONLY)
    probe.addParmTemplate(probe_readout)
    saved = hou.FolderParmTemplate("saved_probes", "Named Probes", folder_type=hou.folderType.Simple)
    saved.addParmTemplate(hou.StringParmTemplate(
        "probe_label", "Name", 1, join_with_next=True,
        help="Choose a label or use the block and point number. Saved points travel with the HIP."))
    saved.addParmTemplate(hou.ButtonParmTemplate(
        "save_probe", "Save Point", **_callback("save_point"),
        help="Keep this point's original ID, body and mesh identity before clipping."))
    saved.addParmTemplate(_menu_script(hou.StringParmTemplate(
        "saved_probe", "Saved Point", 1, menu_type=hou.menuType.Normal,
        help="The saved point to recall or remove. Switch Source Block to inspect other blocks."),
        "saved_probe_menu"))
    saved.addParmTemplate(hou.ButtonParmTemplate(
        "recall_probe", "Recall", join_with_next=True, **_callback("recall_point"),
        help="Recall this point on the same block and ordered mesh."))
    saved.addParmTemplate(hou.ButtonParmTemplate(
        "remove_probe", "Remove", **_callback("remove_point"),
        help="Remove the selected bookmark from this node."))
    saved.addParmTemplate(hou.StringParmTemplate(
        "probe_history_path", "History File", 1,
        string_type=hou.stringParmType.FileReference, file_type=hou.fileType.Any,
        tags={"filechooser_pattern": "*.csv", "filechooser_mode": "write"},
        help="Leave blank for probe_history.csv beside the current PVD."))
    saved.addParmTemplate(hou.ButtonParmTemplate(
        "export_probe_history", "Export Probe Histories", **_callback("export_probe_history"),
        help="Stream the selected field over time for all saved points in this block. "
             "Includes the reference, change, time gap and missing-data notes. "
             "Ignores visibility and clipping. Unmatched points stay blank."))
    status = hou.StringParmTemplate("probe_history_status", "History", 1, default_value=("",),
                                   tags={"editor": "1", "editorlines": "1-3"})
    status.setConditional(hou.parmCondType.DisableWhen, READ_ONLY)
    saved.addParmTemplate(status)
    probe.addParmTemplate(saved)
    return probe


def build_clip_tab():
    section = hou.FolderParmTemplate("section_folder", "Clip / Slice",
                                     folder_type=hou.folderType.Tabs)
    section.addParmTemplate(hou.MenuParmTemplate(
        "clip_mode", "Section Mode", ("off", "clip", "slice"),
        menu_labels=("Off", "Clipping Plane", "Thin Slice"),
        default_value=0,
        help="Cut into the model to see inside. Clipping Plane removes one "
             "side of a plane. Thin Slice keeps only a slab centered on the "
             "plane. Use Limit Glyphs and Fibers to hide vectors that start "
             "outside the section."))
    center = hou.ButtonParmTemplate(
        "center_clip", "Center on Visible",
        script_callback="hou.phm().center_clip(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="Move Plane Origin to the bounding-box center of the current "
             "uncut result. Uses Show Deformed and Visible Bodies on the "
             "Display tab. Leaves the normal, slice thickness and section "
             "mode unchanged. Locked or animated origins are preserved.")
    center.setConditional(hou.parmCondType.DisableWhen, '{ PVD_file == "" }')
    section.addParmTemplate(center)
    for template in (
            hou.FloatParmTemplate(
                "clip_origin", "Plane Origin", 3, default_value=(0, 0, 0),
                help="On load the default origin moves to the scene center. "
                     "If that misses the Source Block, it moves to that "
                     "block's center. Locked or animated values are kept."),
            hou.FloatParmTemplate(
                "clip_direction", "Plane Normal", 3, default_value=(1, 0, 0),
                help="On load the default +X normal aligns with the longest "
                     "axis of the bounds used for the Plane Origin. Locked "
                     "or animated values are kept.")):
        template.setConditional(
            hou.parmCondType.DisableWhen, "{ clip_mode == off }")
        section.addParmTemplate(template)
    clip_keep = hou.MenuParmTemplate(
        "clip_keep", "Clip Side To Keep", ("above", "below"),
        menu_labels=("Above Plane", "Below Plane"), default_value=0,
        help="Which side of the clipping plane stays visible (above = the "
             "side the Plane Normal points to).")
    clip_keep.setConditional(
        hou.parmCondType.DisableWhen, "{ clip_mode != clip }")
    section.addParmTemplate(clip_keep)
    clip_fill = hou.ToggleParmTemplate(
        "clip_fill", "Fill Clipped Surface", default_value=True,
        help="Creates a colored cut surface when clipping closed geometry.")
    clip_fill.setConditional(
        hou.parmCondType.DisableWhen, "{ clip_mode == off }")
    section.addParmTemplate(clip_fill)
    slice_thickness = hou.FloatParmTemplate(
        "slice_thickness", "Slice Thickness", 1, default_value=(0.01,),
        min=1e-8, max=1e9,
        help="Total thickness of the kept slab (centered on Plane Origin, "
             "scene units) in Thin Slice mode.")
    slice_thickness.setConditional(
        hou.parmCondType.DisableWhen, "{ clip_mode != slice }")
    section.addParmTemplate(slice_thickness)
    limit = hou.ToggleParmTemplate(
        "limit_vectors", "Limit Glyphs and Fibers", default_value=False,
        help="Show whole glyphs and fiber lines only at model vertices on "
             "the retained side or inside the slice. A very thin slice "
             "may contain no vertices. Turn off to show every sampled "
             "vector on the selected bodies.")
    limit.setConditional(hou.parmCondType.HideWhen,
                         "{ add_glyphs == 0 show_fibers == 0 }")
    limit.setConditional(hou.parmCondType.DisableWhen, "{ clip_mode == off }")
    section.addParmTemplate(limit)
    return section
