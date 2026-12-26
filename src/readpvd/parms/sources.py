"""Multi-Block and Comparison tab parameter templates."""

import hou

from .helpers import READ_ONLY, _read_only_text


def build_multi_block_tab():
    multi = hou.FolderParmTemplate("multi_block_folder", "Multi-Block",
                                   folder_type=hou.folderType.Tabs)
    multi.addParmTemplate(hou.ToggleParmTemplate(
        "show_multi_blocks", "Show Additional PVD Blocks",
        default_value=False,
        help="Keep the main Source Block shaded and show extra blocks as "
             "colored markers at their sample positions. The legend, probe "
             "and comparison always describe the primary block. Change "
             "Source Block on Main to inspect a different mesh in full."))
    blocks = ("Volume", "Surface", "Contact", "Points")
    for label in blocks:
        slug = label.lower()
        show = hou.ToggleParmTemplate(
            f"multi_{slug}_show", label, default_value=False,
            help=f"Show {label} markers with their own field and ramp. "
                 "The primary block is never drawn twice. Visible Bodies "
                 "hides blocks without body IDs. Clip and Slice test the "
                 "center of each marker.")
        # A checked layer may be switched off during a gap in a live run.
        show.setConditional(hou.parmCondType.DisableWhen,
                            f"{{ source_block == {label} }} "
                            f"{{ has_block_{slug} == 0 multi_{slug}_show == 0 }}")
        show.setJoinWithNext(label in ("Volume", "Contact"))
        multi.addParmTemplate(show)
    multi.addParmTemplate(_read_only_text(
        "multi_block_status", "Layers",
        "hou.pwd().hdaModule().multi_block_status(hou.pwd())",
        "Marker shapes, counts, fields and ranges at this step. Counts show "
        "displayed markers / eligible rows when points repeat or the limit "
        "applies. Change Source Block to see the full data.", "1-4"))
    size = hou.FloatParmTemplate(
        "multi_marker_size", "Marker Scale", 1, default_value=(1.0,),
        min=0.05, max=4.0, min_is_strict=True,
        help="Scale the markers relative to the original primary mesh. "
             "Dense layers use smaller symbols. Their size does not "
             "encode a field value.")
    limit = hou.IntParmTemplate(
        "multi_marker_limit", "Max Markers per Block", 1, default_value=(3000,),
        min=0, max=10000, min_is_strict=True,
        help="Share the budget among visible bodies, then sample evenly "
             "in file order within each. Untagged blocks use file order. "
             "At coincident locations the first sampled value wins. Zero "
             "uses all rows and can be slow on large simulations.")
    for control in (size, limit):
        control.setConditional(hou.parmCondType.DisableWhen, "{ show_multi_blocks == 0 }")
        multi.addParmTemplate(control)
    keys = hou.ToggleParmTemplate(
        "multi_layer_keys", "Show Marker Keys with Viewport Legend",
        default_value=True,
        help="Show a separate ramp and label for each visible marker layer "
             "beside the viewport legend when there is room. The scene "
             "legend always describes the primary result.")
    keys.setConditional(hou.parmCondType.HideWhen,
                        "{ legend_mode == off } { legend_mode == scene }")
    keys.setConditional(hou.parmCondType.DisableWhen, "{ show_multi_blocks == 0 }")
    multi.addParmTemplate(keys)
    for label in blocks:
        slug = label.lower()
        # Each control is disabled when the block is absent from the PVD
        # (folder-level DisableWhen isn't honored, so gate per-control).
        absent = (f"{{ has_block_{slug} == 0 }} "
                  f"{{ source_block == {label} }}")
        inactive = f"{absent} {{ multi_{slug}_show == 0 }}"
        white = inactive + f' {{ multi_{slug}_field == "" }}'
        folder = hou.FolderParmTemplate(
            f"multi_{slug}_folder", label, folder_type=hou.folderType.Simple)
        folder.setConditional(hou.parmCondType.HideWhen,
                              f"{{ source_block == {label} }} {{ multi_{slug}_show == 0 }}")
        field = hou.StringParmTemplate(
            f"multi_{slug}_field", f"{label} Color Field", 1,
            default_value=("",), menu_type=hou.menuType.StringReplace,
            help=f"Field used to color the additional {label} block. Only "
                 "fields present in that block are listed.")
        field.setItemGeneratorScript(
            "hou.phm().multi_block_field_menu(kwargs)")
        field.setItemGeneratorScriptLanguage(hou.scriptLanguage.Python)
        field.setConditional(hou.parmCondType.DisableWhen, inactive)
        folder.addParmTemplate(field)
        reduction = hou.MenuParmTemplate(
            f"multi_{slug}_reduction", f"{label} Field Value",
            ("magnitude", "x", "y", "z"),
            menu_labels=("Magnitude / Scalar", "X Component", "Y Component",
                         "Z Component"), default_value=0,
            help=f"For a vector field on the {label} block, show its length "
                 "or one component. Scalars keep their signed value. For a "
                 "matrix these options show its Frobenius norm or diagonal.")
        reduction.setConditional(hou.parmCondType.DisableWhen, white)
        folder.addParmTemplate(reduction)
        rng = hou.FloatParmTemplate(
            f"multi_{slug}_range", f"{label} Displayed Range", 2,
            default_value=(0.0, 1.0),
            help=f"Minimum and maximum value mapped to the {label} color "
                 "ramp. This block has its own range, independent of the "
                 "main result's.")
        rng.setConditional(hou.parmCondType.DisableWhen, white)
        folder.addParmTemplate(rng)
        fit = hou.ButtonParmTemplate(
            f"multi_{slug}_fit", f"Fit {label} Range to This Step",
            script_callback="hou.phm().fit_overlay_range(kwargs)",
            script_callback_language=hou.scriptLanguage.Python,
            help="Use all finite values of this layer in the visible bodies "
                 "and section before sampling. The primary range stays unchanged.")
        fit.setConditional(hou.parmCondType.DisableWhen, white)
        folder.addParmTemplate(fit)
        block_ramp = hou.RampParmTemplate(
            f"multi_{slug}_ramp", f"{label} Color Ramp",
            hou.rampParmType.Color,
            help=f"Color ramp used for the additional {label} block.")
        block_ramp.setConditional(hou.parmCondType.DisableWhen, white)
        folder.addParmTemplate(block_ramp)
        multi.addParmTemplate(folder)
    return multi


def build_comparison_tab():
    compare = hou.FolderParmTemplate("comparison_folder", "Comparison",
                                     folder_type=hou.folderType.Tabs)
    compare.addParmTemplate(hou.ToggleParmTemplate(
        "reference_enable", "Compare With Reference Frame",
        default_value=False,
        script_callback="hou.phm().reference_options_changed(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="Colors the active field by its change from a selected frame. "
             "Requires matching point topology. Parses the reference frame in "
             "addition to the current one, so each frame change does a little "
             "more work while this is on."))
    ref_frame = hou.IntParmTemplate(
        "reference_frame", "Reference Frame", 1, default_value=(0,), min=0,
        script_callback="hou.phm().reference_options_changed(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="Houdini frame to compare against: the time step that frame "
             "shows (through Time Mapping, like the playbar) is the "
             "reference; the status line names the step. 0 shows the first "
             "step, usually the undeformed start. The mesh must have the same "
             "points in both frames.")
    ref_frame.setConditional(
        hou.parmCondType.DisableWhen, "{ reference_enable == 0 }")
    compare.addParmTemplate(ref_frame)
    ref_mode = hou.MenuParmTemplate(
        "reference_mode", "Comparison Value",
        ("difference", "absolute", "percent"),
        menu_labels=("Current Minus Reference", "Absolute Difference",
                     "Percentage Change"), default_value=0,
        script_callback="hou.phm().reference_options_changed(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="What to color: the signed change since the reference frame, "
             "its magnitude, or the change as a percentage of the reference "
             "value.")
    ref_mode.setConditional(
        hou.parmCondType.DisableWhen, "{ reference_enable == 0 }")
    compare.addParmTemplate(ref_mode)
    ref_status = hou.StringParmTemplate(
        "reference_status", "Reference Comparison Status", 1,
        default_value=("Comparison is disabled.",),
        help="Read-only: whether the reference frame could be loaded and "
             "matched to the current one.")
    ref_status.setConditional(hou.parmCondType.DisableWhen, READ_ONLY)
    compare.addParmTemplate(ref_status)
    return compare
