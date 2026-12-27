"""Build MSH_Reader::3.0 (.hdanc). Run under hython via src/build_all.py."""

import os
import sys

import hou

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
import hda_build  # noqa: E402
import section_build  # noqa: E402

if __package__:
    from . import runtime_manifest
else:
    import runtime_manifest

TYPE_NAME = runtime_manifest.TYPE_NAME
LABEL = "MSH Reader 3.0"

PYTHON_SOP_CODE = """\
# Thin shim: all logic lives in the asset's PythonModule section.
hou.pwd().parent().hdaModule().cook(hou.pwd())
"""


def build(out_dir):
    with hda_build.build_transaction():
        return _build(out_dir)


def _build(out_dir):
    hda_path = os.path.join(out_dir, "sop_MSH_Reader.3.0.hdanc")
    asset = hda_build.new_asset("Sop", TYPE_NAME, LABEL, hda_path)

    # ---- internal network -------------------------------------------------
    py = asset.createNode("python", "read_msh")
    py.parm("python").set(PYTHON_SOP_CODE)

    build_prims = asset.createNode("attribwrangle", "build_prims")
    build_prims.setParms({
        "class": 0,  # detail
        "snippet": hda_build.read_source("msh_reader", "vex", "build_prims.vex"),
    })
    build_prims.setNextInput(py)

    element_attrs = asset.createNode("attribwrangle", "element_attrs")
    element_attrs.setParms({
        "class": 1,  # primitive
        "snippet": hda_build.read_source("msh_reader", "vex", "element_attrs.vex"),
    })
    element_attrs.setNextInput(build_prims)

    cleanup = asset.createNode("attribdelete", "cleanup_arrays")
    cleanup.setParms({
        "ptdel": "__msh_loose",
        "dtldel": "tet_conn tet_entity tet_physical tet_order tet_group "
                  "hex_conn hex_entity hex_physical hex_order hex_group "
                  "tri_conn tri_entity tri_physical tri_order tri_group "
                  "quad_conn quad_entity quad_physical quad_order quad_group "
                  "line_conn line_entity line_physical line_order line_group "
                  "mesh_dim __msh_invalid __msh_uncertain __msh_precision "
                  "__msh_sj __msh_ratio",
    })
    cleanup.setNextInput(element_attrs)

    out = asset.createNode("output", "output0")
    out.setNextInput(cleanup)
    out.setDisplayFlag(True)
    out.setRenderFlag(True)
    asset.layoutChildren()

    # ---- parameters -------------------------------------------------------
    ptg = hou.ParmTemplateGroup()
    file_parm = hou.StringParmTemplate(
        "File", "MSH File", 1,
        string_type=hou.stringParmType.FileReference,
        file_type=hou.fileType.Geometry,
        tags={"filechooser_pattern": "*.msh"},
        help="The Gmsh mesh file to load (.msh version 2.2 or 4.1, text or "
             "binary, including fTetWild output). Nothing needs to be "
             "installed: the file is read directly. Tetrahedra/hexahedra "
             "become Houdini primitives, and the file's physical groups "
             "become the 'Entity' attribute that the PolyFEM node uses as "
             "subdomains.")
    reload_parm = hou.ButtonParmTemplate(
        "reload", "Reload",
        join_with_next=True,
        script_callback="hou.phm().reload(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="Read the file again, e.g. after regenerating the mesh with "
             "the same name.")
    report_parm = hou.ButtonParmTemplate(
        "mesh_report", "Mesh Report",
        script_callback="hou.phm().mesh_report(kwargs)",
        script_callback_language=hou.scriptLanguage.Python,
        help="Open the full mesh summary and quality warnings. Copy the report "
             "to share mesh counts, dimensions and diagnostic group names.")
    report_parm.setConditional(hou.parmCondType.DisableWhen, '{ File == "" }')
    surf_parm = hou.ToggleParmTemplate(
        "import_surfaces", "Import Physical Surfaces", default_value=False,
        help="Also load lower-dimensional physical boundary groups tagged in "
             "Gmsh (2D surfaces on 3D meshes, or 1D boundary edges on 2D "
             "meshes) as primitives carrying a 'surface_entity' attribute "
             "(-1 on primary elements). 2D meshes always load their "
             "triangles/quads as the main elements.")
    groups_parm = hou.ToggleParmTemplate(
        "create_groups", "Create Physical Groups", default_value=False,
        help="Create named Houdini primitive groups for each Gmsh physical "
             "group (phys_<name> for primary elements, surf_<name> for "
             "imported boundary patches).")
    summary_parm = hou.StringParmTemplate(
        "mesh_summary", "Mesh Summary", 1,
        default_expression=(
            "hou.pwd().hdaModule().mesh_summary_text(hou.pwd())",),
        default_expression_language=(hou.scriptLanguage.Python,),
        tags={"editor": "1", "editorlines": "3-8"},
        help="Read-only summary of the loaded Gmsh mesh: format version, "
             "dimensions in file units, counts and physical groups. Select "
             "msh_invalid_cells, msh_uncertain_hexes or msh_precision_loss "
             "to inspect flagged primitives. Quality uses the corner geometry.")
    summary_parm.setConditional(
        hou.parmCondType.DisableWhen, "{ File != __msh_read_only_sentinel__ }")
    ptg.append(file_parm)
    ptg.append(reload_parm)
    ptg.append(report_parm)
    ptg.append(surf_parm)
    ptg.append(groups_parm)
    inspect = hou.ToggleParmTemplate(
        "inspect_shape", "Inspect Shape Quality", default_value=False,
        help="Add scaled Jacobian and edge ratio attributes to tet and hex "
             "corner cells. These scores do not validate curved elements. "
             "Inversion and precision checks always run.")
    threshold = hou.FloatParmTemplate(
        "shape_threshold", "Flag Below", 1, default_value=(.2,), min=0., max=1.,
        min_is_strict=True, max_is_strict=True,
        help="Group cells with either score below this threshold in "
             "msh_low_quality. The suggested 0.2 is a visual aid. Choose a "
             "threshold appropriate for your model.")
    show = hou.ToggleParmTemplate(
        "show_shape", "Highlight Flagged Cells", default_value=False,
        help="Use orange for low-quality cells and red for invalid cells. "
             "Hide imported surfaces to inspect occluded volume cells.")
    ptg.append(inspect)
    for control in (threshold, show):
        control.setConditional(hou.parmCondType.HideWhen, "{ inspect_shape == 0 }")
        ptg.append(control)
    ptg.append(summary_parm)

    runtime_sections, _ = section_build.build_runtime_sections(
        runtime_manifest.ASSET_TAG, TYPE_NAME, runtime_manifest.PARTS)

    path = hda_build.finalize(
        asset,
        parm_template_group=ptg,
        sections={**runtime_sections,
                  "Help": hda_build.read_source("msh_reader", "Help"),
                  # show the reader's errors AND warnings on the asset
                  # (an inner node's warning does not reach it otherwise)
                  "MessageNodes": "read_msh"},
    )
    return path


if __name__ == "__main__":
    out_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..")
    print("built:", build(os.path.abspath(out_dir)))
