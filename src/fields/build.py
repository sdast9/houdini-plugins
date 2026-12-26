"""Build the standalone Fields & Flow OBJ with Houdini's hython."""
from pathlib import Path
import sys

import hou

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "common"))
import hda_build  # noqa: E402
import section_build  # noqa: E402
from fields import parms, runtime_manifest  # noqa: E402

TYPE_NAME = runtime_manifest.TYPE_NAME
FILE_NAME = "object_stevenabramowitch.dev.PolyFEMFields.1.0.hdanc"
LABEL = "PolyFEM Fields & Flow 1.0"


def build(out_dir):
    with hda_build.build_transaction():
        asset = hda_build.new_asset("GeoObject", TYPE_NAME, LABEL, str(Path(out_dir) / FILE_NAME))
        sources = []
        for name, method, x in (("BOUNDARIES", "cook_boundaries", -1.6),
                                ("FIELD_RESULTS", "cook_results", 1.6)):
            sop = asset.createNode("python", name)
            sop.setPosition(hou.Vector2(x, 2.0))
            sop.parm("python").set(f"hou.pwd().parent().hdaModule().{method}(hou.pwd())")
            sources.append(sop)
        switch = asset.createNode("switch", "view")
        switch.setPosition(hou.Vector2(0, 0.6))
        for source in sources:
            switch.setNextInput(source)
        switch.parm("input").setExpression('ch("../view_results")', hou.exprLanguage.Hscript)
        # A real Output SOP overrides the display branch at /obj level.
        output = asset.createNode("null", "output")
        output.setPosition(hou.Vector2(0, -0.7))
        output.setInput(0, switch)
        # Clean data goes to output. The display branch alone can add arrows.
        arrows = asset.createNode("python", "VECTOR_GUIDES")
        arrows.setInput(0, sources[1])
        arrows.setPosition(hou.Vector2(3.4, .6))
        arrows.parm("python").set("hou.pwd().parent().hdaModule().cook_vectors(hou.pwd())")
        viewer = asset.createNode("switch", "VIEWPORT")
        viewer.setPosition(hou.Vector2(1.8, -1.9))
        viewer.setInput(0, switch)
        viewer.setInput(1, arrows)
        viewer.parm("input").setExpression(
            'ch("../view_results") && ch("../show_vectors")', hou.exprLanguage.Hscript)
        viewer.setDisplayFlag(True)
        output.setRenderFlag(True)

        sections, _ = section_build.build_runtime_sections(
            runtime_manifest.ASSET_TAG, TYPE_NAME, runtime_manifest.PARTS)
        definition = asset.type().definition()
        definition.updateFromNode(asset)
        definition.setParmTemplateGroup(parms.templates())
        for name, text in sections.items():
            definition.addSection(name, text)
        for hook in ("OnCreated", "OnLoaded"):
            definition.addSection(hook, hda_build.read_source("fields", hook + ".py"))
        for name in ("PythonModule", "OnCreated", "OnLoaded"):
            definition.setExtraFileOption(name + "/IsPython", True)
            definition.setExtraFileOption(name + "/IsScript", True)
        definition.addSection("Help", hda_build.read_source("fields", "Help"))
        definition.addSection("Tools.shelf", hda_build.read_source("polyfem", "sections", "Tools.shelf"))
        definition.save(definition.libraryFilePath())
        group = definition.parmTemplateGroup()
        for folder in group.entries():
            if folder.type() == hou.parmTemplateType.Folder and folder.label() in (
                    "Transform", "Render", "Misc"):
                group.hide(folder, True)
        definition.setParmTemplateGroup(group)
        definition.save(definition.libraryFilePath())
        return hda_build.commit_asset(asset)


if __name__ == "__main__":
    print("built:", build(SRC.parent))
